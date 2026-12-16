"""STAGE 4 - Method 3: Bag of Visual Words (BoVW) with SIFT (OpenCV SIFT is allowed).

Three different matrices appear here - do not confuse them:

 1. SIFT descriptor matrix  (n_keypoints_total x 128): one ROW PER KEYPOINT, not per image.
    Each row describes a 16x16 patch around a keypoint by 4x4 cells x 8 gradient
    orientations = 128 values.

 2. Visual vocabulary        (V x 128): the V k-means centroids = the "visual words".
    Learned from at most 200 random descriptors of every TRAIN image only.

 3. BoVW feature matrix      (n_images x V): one ROW PER IMAGE. Column w = fraction of
    the image's keypoints whose nearest word is w (a histogram, L1-normalised so it
    sums to 1; this makes images with many or few keypoints comparable).

Like a text document is described by "how often each word appears", an image is
described by "how often each visual word appears".
"""
import time
from multiprocessing import Pool

import cv2
import numpy as np

from src import config
from src.milestone1.classification.distances import euclidean

# Each worker process opens the image cache once and keeps it here.
_IMAGES = None


def _init(path):
    """Runs once in every worker process: open the image cache (memory-mapped, not copied)."""
    global _IMAGES
    _IMAGES = np.load(path, mmap_mode="r")


def sift_one(rgb):
    """SIFT keypoints and descriptors (n_keypoints x 128) of one image."""
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    max_keypoints = config.load("bovw")["SIFT_MAX_KEYPOINTS"]
    sift = cv2.SIFT_create(nfeatures=max_keypoints)
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    # An image with no keypoints gives None; use an empty (0 x 128) matrix instead.
    if descriptors is None:
        descriptors = np.zeros((0, 128), np.float32)
    return keypoints, descriptors


def _work(rows):
    """Worker job: SIFT for a list of image rows -> list of (descriptors uint8, seconds)."""
    results = []
    for row in rows:
        start_time = time.perf_counter()
        _, descriptors = sift_one(_IMAGES[row])
        # OpenCV SIFT values are already whole numbers 0..255, so uint8 loses nothing.
        descriptors_uint8 = np.clip(np.rint(descriptors), 0, 255).astype(np.uint8)
        results.append((descriptors_uint8, time.perf_counter() - start_time))
    return results


def extract_all_sift(n_images, n_jobs=4):
    """SIFT descriptors of every image (224x224 grey).

    Everything is stored as ONE big matrix (all keypoints of all images on top of
    each other) plus an `offsets` array: the rows of image i are
    offsets[i] .. offsets[i+1]-1. Results are cached on disk.

    Returns (descriptors, offsets, seconds_per_image).
    """
    descriptors_path = config.CACHE_DIR / "sift_descriptors.npy"
    offsets_path = config.CACHE_DIR / "sift_offsets.npy"
    seconds_path = config.CACHE_DIR / "sift_seconds.npy"

    # Already computed before? Just load it.
    if descriptors_path.exists() and offsets_path.exists() and seconds_path.exists():
        return (np.load(descriptors_path, mmap_mode="r"),
                np.load(offsets_path),
                np.load(seconds_path))

    image_size = config.load("bovw")["SIFT_IMAGE_SIZE"]
    image_cache = config.CACHE_DIR / f"images_{image_size}.npy"

    # Split the images into chunks of 64 and run the chunks on n_jobs processes.
    rows = list(range(n_images))
    chunks = [rows[i:i + 64] for i in range(0, n_images, 64)]
    with Pool(n_jobs, initializer=_init, initargs=(str(image_cache),)) as pool:
        chunk_results = pool.map(_work, chunks)

    # Flatten: one (descriptors, seconds) entry per image, in image order.
    per_image = []
    for chunk in chunk_results:
        per_image.extend(chunk)

    # offsets = [0, n0, n0+n1, n0+n1+n2, ...]
    keypoint_counts = np.array([len(descriptors) for descriptors, _ in per_image])
    offsets = np.concatenate([[0], np.cumsum(keypoint_counts)])

    all_descriptors = np.vstack([descriptors for descriptors, _ in per_image])
    seconds = np.array([sec for _, sec in per_image])

    np.save(descriptors_path, all_descriptors)
    np.save(offsets_path, offsets)
    np.save(seconds_path, seconds)
    return np.load(descriptors_path, mmap_mode="r"), offsets, np.load(seconds_path)


def image_descriptors(desc, offsets, image_id):
    """The descriptor rows that belong to one image."""
    return desc[offsets[image_id]:offsets[image_id + 1]]


def vocabulary_sample(desc, offsets, train_ids, max_per_image, seed):
    """At most `max_per_image` random descriptors of every TRAIN image (never VAL/TEST).

    Limiting per image stops images with many keypoints from dominating the vocabulary.
    """
    random_generator = np.random.default_rng(seed)
    sample = []
    for image_id in train_ids:
        descriptors = image_descriptors(desc, offsets, image_id)
        if len(descriptors) > max_per_image:
            chosen_rows = random_generator.choice(len(descriptors), max_per_image, replace=False)
            descriptors = descriptors[np.sort(chosen_rows)]
        sample.append(np.asarray(descriptors))
    return np.vstack(sample).astype(np.float32)


def fit_vocabulary(sample, k, seed, max_iter=100, n_init=1):
    """k-means (library allowed) -> the (k x 128) centroid matrix and the seconds taken.

    Each centroid is one "visual word" (a typical small patch appearance).
    """
    from sklearn.cluster import KMeans
    start_time = time.perf_counter()
    kmeans = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=seed)
    kmeans.fit(sample)
    vocabulary = kmeans.cluster_centers_.astype(np.float32)
    return vocabulary, time.perf_counter() - start_time


def encode(desc, offsets, ids, vocab, batch=20000):
    """BoVW histograms for the images `ids` -> matrix (len(ids), V), each row sums to 1.

    For every keypoint, its word = the centroid with the smallest Euclidean
    distance (our own vectorised distance code). Then we count words per image.
    """
    V = len(vocab)
    n_images = len(ids)
    starts = offsets[ids]
    ends = offsets[ids + 1]

    # All descriptor rows of the chosen images, and which image (0..n_images-1) owns each.
    if n_images:
        descriptor_rows = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)])
    else:
        descriptor_rows = np.array([], int)
    owner_image = np.repeat(np.arange(n_images), ends - starts)

    # Nearest word of every keypoint, in batches to keep the distance matrix small.
    words = np.empty(len(descriptor_rows), dtype=np.int64)
    for start in range(0, len(descriptor_rows), batch):
        batch_rows = descriptor_rows[start:start + batch]
        batch_descriptors = np.asarray(desc[batch_rows], dtype=np.float32)
        D = euclidean(batch_descriptors, vocab)          # (batch, V)
        words[start:start + batch] = D.argmin(axis=1)    # closest centroid

    # Count (image, word) pairs. The pair gets the number image * V + word,
    # so one bincount fills the whole (n_images x V) count table.
    counts = np.bincount(owner_image * V + words, minlength=n_images * V)
    H = counts.reshape(n_images, V).astype(np.float64)

    # L1-normalise each row. An image with 0 keypoints keeps an all-zero row
    # (it is kept, not dropped).
    row_totals = H.sum(axis=1, keepdims=True)
    H = np.divide(H, row_totals, out=np.zeros_like(H), where=row_totals > 0)
    return H.astype(np.float32)
