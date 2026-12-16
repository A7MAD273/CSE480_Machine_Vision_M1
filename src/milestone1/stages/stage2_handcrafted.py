"""STAGE 2 - Method 1: handcrafted descriptors.

Part A (tuning on VAL). The professor leaves bins, LBP radius/neighbours/grid, GLCM
distances/levels, HOG cell/block/bins and the pooling for us to choose. For each family
we compare a few candidate values with a coordinate search: change one parameter, keep
the others fixed, score the family ALONE with our 1-NN (Euclidean, TRAIN-standardised)
on VAL, keep the best value (ties -> fewer features), then move to the next parameter.
Preprocessing = the configuration selected in Stage 1. TEST is not used.

Part B (final extraction). Extract the five families with the chosen parameters for
all 7,349 images and save one matrix per family and split:
    features/milestone1/handcrafted/<family>_<split>_X.npy   rows = images (split order), cols = features
plus X_HANDCRAFTED = [colour | LBP | GLCM | HOG | pooled HOG] (horizontal concatenation:
adds columns, the rows stay the same images).
"""
import numpy as np
import pandas as pd

from src import config
from src.milestone1.features.feature_builder import extract_family, extract_handcrafted, save_matrix, FAMILIES, concat_checked
from src.milestone1.classification.scaling import Standardizer
from src.milestone1.classification.knn import KNN
from src.milestone1.classification.evaluation import accuracy
from src.milestone1.data.splitting import load_splits
from src.milestone1.reporting.experiment_log import log

# (family, parameter key, candidate values, matching feature_config keys)
SEARCH = [
    ("color", "rgb_bins", [8, 16, 32]),
    ("color", "hue_bins", [12, 18, 36]),
    ("lbp", "lbp_PR", [(8, 1), (8, 2), (16, 2)]),
    ("lbp", "lbp_grid", [(2, 2), (3, 3), (4, 4)]),
    ("glcm", "glcm_levels", [16, 32, 64]),
    ("glcm", "glcm_distances", [[1], [1, 2, 4], [1, 2, 4, 8]]),
    ("hog", "hog_cell", [8, 16, 32]),
    ("hog", "hog_bins", [6, 9, 12]),
    ("pooled_hog", "pool_grid", [2, 3, 4]),
]


def _params_from_config():
    c = config.load("feature")
    return {"rgb_bins": c["RGB_HIST_BINS"], "hue_bins": c["HUE_HIST_BINS"],
            "lbp_P": c["LBP_NEIGHBORS"], "lbp_R": c["LBP_RADIUS"], "lbp_grid": (c["LBP_GRID_ROWS"], c["LBP_GRID_COLS"]),
            "glcm_levels": c["GLCM_GRAY_LEVELS"], "glcm_distances": c["GLCM_DISTANCES"],
            "hog_cell": c["HOG_CELL_SIZE"], "hog_block": c["HOG_BLOCK_SIZE"], "hog_bins": c["HOG_ORIENTATION_BINS"],
            "pool_grid": c["HOG_POOLING_GRID"]}


def _score(Xtr, Xva, ytr, yva):
    sc = Standardizer().fit(Xtr)
    return accuracy(yva, KNN(1, "euclidean").fit(sc.transform(Xtr), ytr).predict(sc.transform(Xva)))


def tune(prep, splits, ytr, yva):
    cache = config.CACHE_DIR / f"images_{prep['resize']}.npy"
    params = _params_from_config()
    rows = []
    for family, key, cands in SEARCH:
        results = []
        for v in cands:
            p = dict(params)
            if key == "lbp_PR":
                p["lbp_P"], p["lbp_R"] = v
            else:
                p[key] = v
            Xtr, t = extract_family(cache, splits["train"], prep, family, p)
            Xva, _ = extract_family(cache, splits["val"], prep, family, p)
            acc = _score(Xtr, Xva, ytr, yva)
            results.append((acc, -Xtr.shape[1], v, Xtr.shape[1], t))
            rows.append({"family": family, "parameter": key, "value": str(v), "val_accuracy_1nn": acc,
                         "feature_count": Xtr.shape[1], "ms_per_image": 1000 * t})
            log("stage2", f"tune {family} {key}={v}", val_acc=acc, D=Xtr.shape[1])
        best = max(results, key=lambda r: (round(r[0], 6), r[1]))
        if key == "lbp_PR":
            params["lbp_P"], params["lbp_R"] = best[2]
        else:
            params[key] = best[2]
        for r in rows:
            if r["family"] == family and r["parameter"] == key:
                r["selected"] = r["value"] == str(best[2])
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES_DIR / "stage2_descriptor_tuning.csv", index=False)
    config.update_config("feature",
                         RGB_HIST_BINS=params["rgb_bins"], HUE_HIST_BINS=params["hue_bins"],
                         LBP_NEIGHBORS=params["lbp_P"], LBP_RADIUS=params["lbp_R"],
                         LBP_GRID_ROWS=params["lbp_grid"][0], LBP_GRID_COLS=params["lbp_grid"][1],
                         GLCM_GRAY_LEVELS=params["glcm_levels"], GLCM_DISTANCES=params["glcm_distances"],
                         HOG_CELL_SIZE=params["hog_cell"], HOG_ORIENTATION_BINS=params["hog_bins"],
                         HOG_POOLING_GRID=params["pool_grid"],
                         TUNING={"method": "coordinate search, 1-NN VAL accuracy of each family alone",
                                 "preprocessing": prep, "table": "results/milestone1/tables/stage2_descriptor_tuning.csv"})
    return table, params


def extract_final(prep, splits):
    cache = config.CACHE_DIR / f"images_{prep['resize']}.npy"
    times = {}
    for split in ("train", "val", "test"):
        ids = splits[split]
        y = np.load(config.FEATURES_DIR / "labels" / f"{split}_labels.npy")
        mats, t, t_prep = extract_handcrafted(cache, ids, prep)
        for f in FAMILIES:
            save_matrix("handcrafted", f, split, mats[f], ids, y)
        Xh = concat_checked([mats[f] for f in FAMILIES], [ids] * len(FAMILIES))
        save_matrix("handcrafted", "handcrafted", split, Xh, ids, y)
        times[split] = {"per_family_s": t, "preprocessing_s": t_prep}
        log("stage2", f"handcrafted {split}", shape=list(Xh.shape), **{f: mats[f].shape[1] for f in FAMILIES})
    # time per image for each family = descriptor time + preprocessing (average over all images)
    n = {s: len(splits[s]) for s in splits}
    tot = sum(n.values())
    per = {f: sum(times[s]["per_family_s"][f] * n[s] for s in n) / tot for f in FAMILIES}
    tp = sum(times[s]["preprocessing_s"] * n[s] for s in n) / tot
    cost = {"time_per_image_s": per, "preprocessing_per_image_s": tp,
            "handcrafted_total_per_image_s": tp + sum(per[f] for f in FAMILIES if f != "pooled_hog") + per["pooled_hog"] - per["hog"],
            "note": "pooled_hog time includes the HOG it is pooled from; image decoding + resizing are excluded (cached once)"}
    config.save_json(cost, config.COST_DIR / "handcrafted_extraction_time.json")
    return cost


def run():
    splits = load_splits()
    ytr = np.load(config.FEATURES_DIR / "labels" / "train_labels.npy")
    yva = np.load(config.FEATURES_DIR / "labels" / "val_labels.npy")
    sel = config.load("preprocessing")["SELECTED"]
    prep = {k: sel[k] for k in ("resize", "filter", "contrast", "normalisation")}
    tune(prep, splits, ytr, yva)
    extract_final(prep, splits)


if __name__ == "__main__":
    run()
