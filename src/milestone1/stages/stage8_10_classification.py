"""STAGES 8-10 - standardisation, 1-NN and K-NN grid search for every feature set.

For each feature set F (colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, transformer, BoVW, ALL):
  1. Standardise with TRAIN mean/std (shape unchanged, values change). Raw matrices stay on disk.
  2. 1-NN Euclidean -> VAL and TEST accuracy / macro-F1 (1-NN has no settings, so nothing is tuned).
  3. K-NN grid on VAL: K in {3,5,9,15} x distance in {euclidean, cosine}, uniform votes.
     Best = highest VAL accuracy (ties: smaller K, then euclidean).
  4. The chosen setting is evaluated on TEST exactly once.
Predictions are a separate vector per split (results/milestone1/predictions/*.npy).
Efficiency: for one distance the K = 15 nearest neighbours are computed once and the
predictions for K = 3, 5, 9 use their first K columns (same result as recomputing).
"""
import time

import numpy as np
import pandas as pd

from src import config
from src.milestone1.features.feature_builder import load_matrix
from src.milestone1.classification.scaling import Standardizer
from src.milestone1.classification.knn import KNN
from src.milestone1.classification.evaluation import accuracy, macro_f1, confusion_matrix
from src.milestone1.reporting.experiment_log import log

C = 37


def standardised(name, save=True):
    Xtr, _, ytr = load_matrix(name, "train")
    Xva, _, yva = load_matrix(name, "val")
    Xte, _, yte = load_matrix(name, "test")
    sc = Standardizer().fit(Xtr)
    if save:   # the demo notebook passes save=False so it does not change any file
        (config.FEATURES_DIR / "scalers").mkdir(exist_ok=True)
        sc.save(config.FEATURES_DIR / "scalers" / f"{name}_scaler.npz")
    return sc.transform(Xtr), ytr, sc.transform(Xva), yva, sc.transform(Xte), yte, sc


def evaluate_set(name, save=True):
    cfg = config.load("experiment")
    Xtr, ytr, Xva, yva, Xte, yte, sc = standardised(name, save)
    res = {"feature_set": name, "feature_count": Xtr.shape[1], "constant_columns": sc.n_constant_}
    # --- 1-NN
    nn = KNN(1, "euclidean").fit(Xtr, ytr)
    t = time.perf_counter(); p_va = nn.predict(Xva); t1 = (time.perf_counter() - t) / len(Xva)
    p_te = nn.predict(Xte)
    res.update({"nn1_val_acc": accuracy(yva, p_va), "nn1_val_f1": macro_f1(yva, p_va, C),
                "nn1_test_acc": accuracy(yte, p_te), "nn1_test_f1": macro_f1(yte, p_te, C),
                "nn1_predict_ms_per_image": 1000 * t1})
    # --- grid on VAL
    grid = []
    kmax = max(cfg["KNN_K_VALUES"])
    for dist in cfg["KNN_DISTANCES"]:
        knn = KNN(kmax, dist).fit(Xtr, ytr)
        idx, _ = knn.neighbours(Xva)
        for K in cfg["KNN_K_VALUES"]:
            p = knn.predict_from_neighbours(idx, K)
            grid.append({"feature_set": name, "K": K, "distance": dist, "val_acc": accuracy(yva, p),
                         "val_f1": macro_f1(yva, p, C)})
    order = {"euclidean": 0, "cosine": 1}
    best = max(grid, key=lambda g: (round(g["val_acc"], 9), -g["K"], -order[g["distance"]]))
    for g in grid:
        g["chosen"] = g is best
    # --- TEST once with the chosen setting
    knn = KNN(best["K"], best["distance"]).fit(Xtr, ytr)
    pk_va = knn.predict(Xva)
    t = time.perf_counter(); pk_te = knn.predict(Xte); tk = (time.perf_counter() - t) / len(Xte)
    res.update({"knn_K": best["K"], "knn_distance": best["distance"],
                "knn_val_acc": accuracy(yva, pk_va), "knn_val_f1": macro_f1(yva, pk_va, C),
                "knn_test_acc": accuracy(yte, pk_te), "knn_test_f1": macro_f1(yte, pk_te, C),
                "knn_predict_ms_per_image": 1000 * tk})
    for g in grid:
        g["test_acc_chosen_only"] = res["knn_test_acc"] if g["chosen"] else None
    if save:
        np.save(config.PRED_DIR / f"{name}_1nn_val_pred.npy", p_va); np.save(config.PRED_DIR / f"{name}_1nn_test_pred.npy", p_te)
        np.save(config.PRED_DIR / f"{name}_knn_val_pred.npy", pk_va); np.save(config.PRED_DIR / f"{name}_knn_test_pred.npy", pk_te)
        np.save(config.METRICS_DIR / f"cm_{name}_knn_val.npy", confusion_matrix(yva, pk_va, C))
        np.save(config.METRICS_DIR / f"cm_{name}_knn_test.npy", confusion_matrix(yte, pk_te, C))
        np.save(config.METRICS_DIR / f"cm_{name}_1nn_test.npy", confusion_matrix(yte, p_te, C))
    if save:
        log("stage10", f"{name}", nn1_val=res["nn1_val_acc"], knn=f"K={best['K']} {best['distance']}",
            knn_val=res["knn_val_acc"], knn_test=res["knn_test_acc"])
    return res, grid


def run():
    sets = config.load("experiment")["FEATURE_SETS"]
    rows, grids = [], []
    for name in sets:
        r, g = evaluate_set(name)
        rows.append(r); grids.extend(g)
    t12 = pd.DataFrame(rows)
    t12.to_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv", index=False)
    t13 = pd.DataFrame(grids)
    t13.to_csv(config.TABLES_DIR / "table_1_3_knn_grid.csv", index=False)
    chosen = {r["feature_set"]: {"K": int(r["knn_K"]), "distance": r["knn_distance"]} for r in rows}
    config.save_json(chosen, config.METRICS_DIR / "knn_chosen_settings.json")
    return t12, t13


if __name__ == "__main__":
    run()
