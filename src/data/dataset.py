"""STAGE 0 - read the Oxford-IIIT Pet annotation lists and build the dataset index.

Annotation line format (annotations/trainval.txt and test.txt):
    <image_name> <class_id 1..37> <species 1=cat 2=dog> <breed_id within species>
We build ONE index table for all 7,349 images:
    image_id (0..7348, stable: sorted by official list then by name),
    image_name, label (0..36), breed, species, official_split.
The image_id is the row identity used by every feature matrix in the project.
"""
import time
import numpy as np
import pandas as pd
from PIL import Image

from src import config


def read_annotation_list(path, official_split):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            name, cls, species, _ = line.split()
            rows.append({"image_name": name, "label": int(cls) - 1,
                         "species": "cat" if species == "1" else "dog",
                         "official_split": official_split})
    return rows


def breed_from_name(name):
    """'american_bulldog_12' -> 'american_bulldog' (breed = name without the number)."""
    return name.rsplit("_", 1)[0]


def build_index(root=None):
    root = root or config.dataset_path()
    ann = root / "annotations"
    rows = read_annotation_list(ann / "trainval.txt", "trainval") + \
        read_annotation_list(ann / "test.txt", "test")
    df = pd.DataFrame(rows)
    df["breed"] = df["image_name"].map(breed_from_name)
    df = df.sort_values(["official_split", "image_name"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "image_id", np.arange(len(df)))
    df["path"] = df["image_name"].map(lambda n: str(root / "images" / f"{n}.jpg"))
    return df


def breed_names(df):
    """List of 37 breed names, position = label."""
    return df.drop_duplicates("label").sort_values("label")["breed"].tolist()


def load_rgb(path):
    """Read any image (JPEG/PNG/CMYK/greyscale/RGBA) as uint8 RGB (H, W, 3)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def validate(df):
    """Checks: 7,349 images, 37 breeds, unique ids/names, every file readable."""
    report = {"n_images": len(df), "n_breeds": df["label"].nunique(),
              "unique_ids": bool(df["image_id"].is_unique),
              "unique_names": bool(df["image_name"].is_unique),
              "label_breed_consistent": bool(df.groupby("label")["breed"].nunique().max() == 1)}
    sizes, bad = [], []
    t0 = time.perf_counter()
    for p in df["path"]:
        try:
            with Image.open(p) as im:
                sizes.append((im.width, im.height, im.mode))
        except Exception as e:      # never silently drop an image: we report it
            bad.append((p, str(e)))
            sizes.append((None, None, None))
    report["unreadable"] = bad
    report["scan_seconds"] = time.perf_counter() - t0
    w = np.array([s[0] for s in sizes if s[0]]); h = np.array([s[1] for s in sizes if s[1]])
    report["width"] = {"min": int(w.min()), "max": int(w.max()), "mean": float(w.mean())}
    report["height"] = {"min": int(h.min()), "max": int(h.max()), "mean": float(h.mean())}
    report["modes"] = pd.Series([s[2] for s in sizes]).value_counts().to_dict()
    df = df.copy()
    df["width"] = [s[0] for s in sizes]; df["height"] = [s[1] for s in sizes]; df["mode"] = [s[2] for s in sizes]
    return df, report


def _resize_one(args):
    import cv2
    path, size = args
    img = load_rgb(path)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def resized_cache(df, size, n_jobs=4):
    """All images resized to size x size, uint8 array (N, size, size, 3) in image_id order.
    Cached in data/cache/images_<size>.npy so later experiments do not decode JPEGs again.
    Resizing uses cv2.resize (library resizing is allowed by the professor)."""
    path = config.CACHE_DIR / f"images_{size}.npy"
    if path.exists():
        arr = np.load(path, mmap_mode="r")
        if arr.shape[0] == len(df):
            return arr
    from multiprocessing import Pool
    with Pool(n_jobs) as pool:
        imgs = pool.map(_resize_one, [(p, size) for p in df["path"]], chunksize=64)
    arr = np.stack(imgs)
    np.save(path, arr)
    return np.load(path, mmap_mode="r")
