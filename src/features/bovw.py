"""STAGE 4 - Method 3: Bag of Visual Words with SIFT (OpenCV SIFT is allowed).

Three different matrices appear here - do not confuse them:
 1. SIFT descriptor matrix  (n_keypoints_total x 128): one ROW PER KEYPOINT, not per image.
    Each row describes a 16x16 patch around a keypoint by 4x4 cells x 8 gradient
    orientations = 128 values.
 2. Visual vocabulary        (V x 128): the V k-means centroids = "visual words",
    learned from at most 200 random descriptors of every TRAIN image only.
 3. BoVW feature matrix      (n_images x V): one ROW PER IMAGE; column w = fraction of the
    image's keypoints whose nearest word is w (histogram, L1-normalised -> sums to 1,
    so images with many or few keypoints are comparable).
"""
import time
from multiprocessing import Pool

import cv2
import numpy as np

from src import config
from src.classification.distances import euclidean

_IMAGES = None


def _init(path):
    global _IMAGES
    _IMAGES = np.load(path, mmap_mode="r")


def sift_one(rgb):
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=config.load("bovw")["SIFT_MAX_KEYPOINTS"])
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        desc = np.zeros((0, 128), np.float32)
    return kps, desc


def _work(rows):
    out = []
    for r in rows:
        t = time.perf_counter()
        _, d = sift_one(_IMAGES[r])
        out.append((np.clip(np.rint(d), 0, 255).astype(np.uint8), time.perf_counter() - t))
    return out


def extract_all_sift(n_images, n_jobs=4):
    """SIFT descriptors of every image (224x224 grey), cached as one uint8 matrix
    (OpenCV SIFT values are already integers 0..255) + per-image offsets."""
    dpath, opath = config.CACHE_DIR / "sift_descriptors.npy", config.CACHE_DIR / "sift_offsets.npy"
    tpath = config.CACHE_DIR / "sift_seconds.npy"
    if dpath.exists() and opath.exists() and tpath.exists():
        return np.load(dpath, mmap_mode="r"), np.load(opath), np.load(tpath)
    cache = config.CACHE_DIR / f"images_{config.load('bovw')['SIFT_IMAGE_SIZE']}.npy"
    rows = list(range(n_images))
    chunks = [rows[i:i + 64] for i in range(0, n_images, 64)]
    with Pool(n_jobs, initializer=_init, initargs=(str(cache),)) as pool:
        parts = pool.map(_work, chunks)
    res = [r for p in parts for r in p]
    counts = np.array([len(r[0]) for r in res])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    np.save(dpath, np.vstack([r[0] for r in res])); np.save(opath, offsets)
    np.save(tpath, np.array([r[1] for r in res]))
    return np.load(dpath, mmap_mode="r"), offsets, np.load(tpath)


def image_descriptors(desc, offsets, image_id):
    return desc[offsets[image_id]:offsets[image_id + 1]]


def vocabulary_sample(desc, offsets, train_ids, max_per_image, seed):
    """At most `max_per_image` random descriptors of every TRAIN image (never VAL/TEST)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in train_ids:
        d = image_descriptors(desc, offsets, i)
        if len(d) > max_per_image:
            d = d[np.sort(rng.choice(len(d), max_per_image, replace=False))]
        out.append(np.asarray(d))
    return np.vstack(out).astype(np.float32)


def fit_vocabulary(sample, k, seed, max_iter=100, n_init=1):
    """k-means (library allowed): returns the (k x 128) centroid matrix and seconds."""
    from sklearn.cluster import KMeans
    t = time.perf_counter()
    km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=seed).fit(sample)
    return km.cluster_centers_.astype(np.float32), time.perf_counter() - t


def encode(desc, offsets, ids, vocab, batch=20000):
    """BoVW histograms for the images `ids` -> (len(ids), V), L1-normalised.
    Nearest word = smallest Euclidean distance to a centroid (our vectorised code)."""
    V = len(vocab)
    starts, ends = offsets[ids], offsets[ids + 1]
    sel = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)]) if len(ids) else np.array([], int)
    owner = np.repeat(np.arange(len(ids)), ends - starts)
    words = np.empty(len(sel), dtype=np.int64)
    for s in range(0, len(sel), batch):
        D = euclidean(np.asarray(desc[sel[s:s + batch]], dtype=np.float32), vocab)
        words[s:s + batch] = D.argmin(axis=1)
    H = np.bincount(owner * V + words, minlength=len(ids) * V).reshape(len(ids), V).astype(np.float64)
    tot = H.sum(axis=1, keepdims=True)
    H = np.divide(H, tot, out=np.zeros_like(H), where=tot > 0)   # 0 keypoints -> all-zero row (kept, not dropped)
    return H.astype(np.float32)
