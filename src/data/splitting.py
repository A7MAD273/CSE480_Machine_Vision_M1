"""STAGE 0 - stratified TRAIN / VAL split of the official trainval set.

Why stratify? Each breed has ~100 trainval images. A purely random 20 % draw
could give one breed 12 VAL images and another 28, so VAL accuracy would mix
"how good are the features" with "which breeds happen to be in VAL". Splitting
inside every breed keeps the breed proportions identical in TRAIN and VAL.

The indices are saved ONCE (data/splits/*.npy) and every later stage loads them;
`make_splits` refuses to overwrite existing files unless force=True.
"""
import numpy as np

from src import config


def stratified_split(labels, val_ratio, seed):
    """labels: (N,) ints. Returns (train_pos, val_pos) positions into `labels`."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in np.unique(labels):
        pos = np.flatnonzero(labels == c)
        rng.shuffle(pos)
        n_val = int(round(val_ratio * len(pos)))
        val.extend(pos[:n_val]); train.extend(pos[n_val:])
    return np.sort(np.array(train)), np.sort(np.array(val))


def make_splits(df, force=False):
    files = {s: config.SPLITS_DIR / f"{s}_indices.npy" for s in ("train", "val", "test")}
    if all(f.exists() for f in files.values()) and not force:
        return load_splits()
    cfg = config.load("dataset")
    tv = df[df.official_split == "trainval"]
    tr_pos, va_pos = stratified_split(tv["label"].to_numpy(), cfg["VAL_RATIO"], cfg["RANDOM_SEED"])
    splits = {"train": tv["image_id"].to_numpy()[tr_pos],
              "val": tv["image_id"].to_numpy()[va_pos],
              "test": df[df.official_split == "test"]["image_id"].to_numpy()}
    for s, ids in splits.items():
        np.save(files[s], ids.astype(np.int64))
    return splits


def load_splits():
    """{'train': image_ids, 'val': image_ids, 'test': image_ids} (int64, sorted)."""
    return {s: np.load(config.SPLITS_DIR / f"{s}_indices.npy") for s in ("train", "val", "test")}


def check_no_overlap(splits):
    a, b, c = (set(splits[s].tolist()) for s in ("train", "val", "test"))
    return not (a & b) and not (a & c) and not (b & c)
