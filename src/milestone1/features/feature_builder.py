"""Builds feature matrices (rows = images in image_id order, columns = features),
concatenates them and validates them.

Handcrafted extraction runs in parallel worker processes (one chunk of images per
task). For every image we time each family separately with time.perf_counter, so
the reported "time per image" is real measured CPU time of OUR code on this machine.
"""
import time
from multiprocessing import Pool

import numpy as np

from src import config
from src.milestone1.preprocessing.preprocessing import apply_pipeline
from src.milestone1.features.handcrafted.color_features import color_features
from src.milestone1.features.handcrafted.lbp import lbp_features
from src.milestone1.features.handcrafted.glcm import glcm_features
from src.milestone1.features.handcrafted.hog import hog_blocks
from src.milestone1.features.handcrafted.pooled_hog import pooled_hog_features

FAMILIES = ["color", "lbp", "glcm", "hog", "pooled_hog"]

_IMAGES = None


def _init(cache_path):
    global _IMAGES
    _IMAGES = np.load(cache_path, mmap_mode="r")


def extract_one(rgb, prep, params=None):
    """One image -> ({family: vector}, {family: seconds}, preprocessing seconds)."""
    p = params or {}
    t0 = time.perf_counter()
    x = apply_pipeline(np.asarray(rgb), prep)
    t_prep = time.perf_counter() - t0
    out, tm = {}, {}
    t = time.perf_counter(); out["color"] = color_features(x, p.get("rgb_bins"), p.get("hue_bins")); tm["color"] = time.perf_counter() - t
    t = time.perf_counter(); out["lbp"] = lbp_features(x, p.get("lbp_P"), p.get("lbp_R"), p.get("lbp_grid")); tm["lbp"] = time.perf_counter() - t
    t = time.perf_counter(); out["glcm"] = glcm_features(x); tm["glcm"] = time.perf_counter() - t
    t = time.perf_counter(); B = hog_blocks(x, p.get("hog_cell"), p.get("hog_block"), p.get("hog_bins"))
    out["hog"] = B.ravel().astype(np.float32); tm["hog"] = time.perf_counter() - t
    t = time.perf_counter(); out["pooled_hog"] = pooled_hog_features(x, p.get("pool_grid"), blocks=B)
    tm["pooled_hog"] = time.perf_counter() - t + tm["hog"]      # pooled HOG needs the HOG blocks first
    return out, tm, t_prep


def _work(args):
    rows, prep, params = args
    res = []
    for r in rows:
        res.append(extract_one(_IMAGES[r], prep, params))
    return res


def extract_handcrafted(cache_path, rows, prep, params=None, n_jobs=None):
    """rows: positions inside the cached image array (= image_ids).
    Returns {family: (len(rows), D) float32}, {family: mean seconds per image}, prep seconds/img."""
    n_jobs = n_jobs or config.load("experiment")["N_JOBS"]
    chunks = [rows[i:i + 64] for i in range(0, len(rows), 64)]
    with Pool(n_jobs, initializer=_init, initargs=(str(cache_path),)) as pool:
        parts = pool.map(_work, [(c, prep, params) for c in chunks])
    res = [r for part in parts for r in part]
    mats = {f: np.stack([r[0][f] for r in res]) for f in FAMILIES}
    times = {f: float(np.mean([r[1][f] for r in res])) for f in FAMILIES}
    t_prep = float(np.mean([r[2] for r in res]))
    return mats, times, t_prep


# ----------------------------------------------------------------- saving / loading
def save_matrix(group, name, split, X, ids, labels):
    """features/milestone1/<group>/<name>_<split>_X.npy  +  shared ids/labels in features/milestone1/image_ids|labels."""
    d = config.FEATURES_DIR / group
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{name}_{split}_X.npy", np.asarray(X, dtype=np.float32))
    np.save(config.FEATURES_DIR / "image_ids" / f"{split}_image_ids.npy", np.asarray(ids, dtype=np.int64))
    np.save(config.FEATURES_DIR / "labels" / f"{split}_labels.npy", np.asarray(labels, dtype=np.int64))


GROUP_OF = {"color": "handcrafted", "lbp": "handcrafted", "glcm": "handcrafted", "hog": "handcrafted",
            "pooled_hog": "handcrafted", "handcrafted": "handcrafted", "transformer": "transformer",
            "bovw": "bovw", "all": "all"}


def load_matrix(name, split):
    """Returns X, image_ids, labels for a feature set and split (all row-aligned)."""
    if name.startswith("mrmr"):
        X = np.load(config.FEATURES_DIR / "mrmr" / f"{name}_{split}_X.npy")
    else:
        X = np.load(config.FEATURES_DIR / GROUP_OF[name] / f"{name}_{split}_X.npy")
    ids = np.load(config.FEATURES_DIR / "image_ids" / f"{split}_image_ids.npy")
    y = np.load(config.FEATURES_DIR / "labels" / f"{split}_labels.npy")
    return X, ids, y


def concat_checked(blocks, ids_list):
    """Horizontal concatenation (adds COLUMNS). Refuses if the image ids of the
    blocks differ in any position - that would glue features of different images."""
    ref = np.asarray(ids_list[0])
    for ids, X in zip(ids_list, blocks):
        assert np.array_equal(np.asarray(ids), ref), "image ids differ - refusing to concatenate"
        assert X.shape[0] == len(ref), "row count differs from the id list"
    return np.hstack(blocks)


def validate_matrix(X, ids, y, expected_ids, n_cols=None):
    """Shape, alignment and finiteness checks; returns a dict (all True = OK)."""
    return {"rows_match_ids": X.shape[0] == len(ids) == len(y),
            "ids_match_split": bool(np.array_equal(ids, expected_ids)),
            "finite": bool(np.isfinite(X).all()),
            "cols_ok": True if n_cols is None else X.shape[1] == n_cols,
            "labels_in_range": bool((y >= 0).all() and (y < 37).all())}


# ----------------------------------------------------------------- single family (Stage 2 tuning)
def family_vector(x, family, p):
    if family == "color":
        return color_features(x, p.get("rgb_bins"), p.get("hue_bins"))
    if family == "lbp":
        return lbp_features(x, p.get("lbp_P"), p.get("lbp_R"), p.get("lbp_grid"))
    if family == "glcm":
        return glcm_features(x, p.get("glcm_distances"), None, p.get("glcm_levels"))
    if family == "hog":
        return hog_blocks(x, p.get("hog_cell"), p.get("hog_block"), p.get("hog_bins")).ravel().astype(np.float32)
    if family == "pooled_hog":
        B = hog_blocks(x, p.get("hog_cell"), p.get("hog_block"), p.get("hog_bins"))
        return pooled_hog_features(x, p.get("pool_grid"), blocks=B)
    raise ValueError(family)


def _family_work(args):
    rows, prep, family, params = args
    out = []
    for r in rows:
        x = apply_pipeline(np.asarray(_IMAGES[r]), prep)
        t = time.perf_counter()
        v = family_vector(x, family, params)
        out.append((v, time.perf_counter() - t))
    return out


def extract_family(cache_path, rows, prep, family, params, n_jobs=None):
    n_jobs = n_jobs or config.load("experiment")["N_JOBS"]
    chunks = [rows[i:i + 64] for i in range(0, len(rows), 64)]
    with Pool(n_jobs, initializer=_init, initargs=(str(cache_path),)) as pool:
        parts = pool.map(_family_work, [(c, prep, family, params) for c in chunks])
    res = [r for p in parts for r in p]
    return np.stack([r[0] for r in res]), float(np.mean([r[1] for r in res]))
