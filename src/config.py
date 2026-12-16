"""Central place for paths and for reading/writing the JSON configuration files.

Every stage reads its parameters from config/milestone1/*.json so that a value is written
in exactly one place. Stages that *choose* a value on VAL (preprocessing,
vocabulary size, ...) write the choice back with `update_config`, and later
stages read it from there.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config" / "milestone1"
DATA_DIR = ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
CACHE_DIR = DATA_DIR / "cache"          # resized image caches (not committed)
FEATURES_DIR = ROOT / "features" / "milestone1"
RESULTS_DIR = ROOT / "results" / "milestone1"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
PRED_DIR = RESULTS_DIR / "predictions"
COST_DIR = RESULTS_DIR / "cost_analysis"
DOCS_DIR = ROOT / "docs" / "milestone1"

for _d in [SPLITS_DIR, CACHE_DIR, TABLES_DIR, FIGURES_DIR, METRICS_DIR, PRED_DIR, COST_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


_CACHE = {}


def load(name):
    """load('dataset') -> dict from config/milestone1/dataset_config.json.
    Cached and re-read only when the file changes (descriptors call it per image)."""
    path = CONFIG_DIR / f"{name}_config.json"
    mtime = path.stat().st_mtime_ns
    hit = _CACHE.get(name)
    if hit is None or hit[0] != mtime:
        with open(path, encoding="utf-8") as f:
            hit = (mtime, json.load(f))
        _CACHE[name] = hit
    return dict(hit[1])


def update_config(name, **values):
    """Write chosen values back into config/milestone1/<name>_config.json (keeps other keys)."""
    cfg = load(name)
    cfg.update(values)
    with open(CONFIG_DIR / f"{name}_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return cfg


def dataset_path():
    """Dataset folder. The environment variable PETS_DIR overrides the JSON value."""
    p = os.environ.get("PETS_DIR") or load("dataset")["DATASET_PATH"]
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_default)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
