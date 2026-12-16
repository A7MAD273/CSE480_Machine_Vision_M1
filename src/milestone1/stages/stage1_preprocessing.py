"""STAGE 1 - preprocessing study: change ONE step at a time.

Fixed for every experiment
  * descriptor: ALL handcrafted families (colour + LBP + GLCM + HOG + pooled HOG) with the
    default parameters of config/milestone1/feature_config.json;
  * classifier: our 1-NN, Euclidean distance, features standardised with TRAIN statistics;
  * data: TRAIN (2,944 images) as the neighbours, VAL (736) to score. TEST is not touched.
Changed: exactly one preprocessing step relative to the BASELINE
  (128x128, no filter, no contrast change, no normalisation).

Matrix view (per experiment):
  input  : images of TRAIN and VAL at the experiment's resolution
  output : X_train (2944 x D), X_val (736 x D); D depends only on the resolution
  result : one number, the VAL 1-NN accuracy -> one row of Table 1.1.

Decision rule (written before looking at the numbers):
  for each group (filter, contrast, normalisation, resolution) keep the option with the
  highest VAL accuracy if it beats the baseline, otherwise keep the baseline option.
  If more than one group changed, run that combination once more and keep it only if
  it is at least as good as the best single change (otherwise keep the best single change).
"""
import numpy as np
import pandas as pd

from src import config
from src.milestone1.preprocessing import preprocessing
from src.milestone1.features.feature_builder import extract_handcrafted, FAMILIES
from src.milestone1.classification.scaling import Standardizer
from src.milestone1.classification.knn import KNN
from src.milestone1.classification.evaluation import accuracy
from src.milestone1.data.splitting import load_splits
from src.milestone1.reporting.experiment_log import log

BASE = {"resize": 128, "filter": "none", "contrast": "none", "normalisation": "none"}
EXPERIMENTS = [
    ("B0", "baseline", {}),
    ("F1", "filter", {"filter": "mean"}),
    ("F2", "filter", {"filter": "gaussian"}),
    ("F3", "filter", {"filter": "median"}),
    ("C1", "contrast", {"contrast": "hist_eq"}),
    ("C2", "contrast", {"contrast": "stretch"}),
    ("N1", "normalisation", {"normalisation": "per_image"}),
    ("R1", "resize", {"resize": 96}),
    ("R2", "resize", {"resize": 64}),
]


def one_nn_val(mats_tr, mats_va, ytr, yva, families):
    Xtr = np.hstack([mats_tr[f] for f in families]); Xva = np.hstack([mats_va[f] for f in families])
    sc = Standardizer().fit(Xtr)
    p = KNN(1, "euclidean").fit(sc.transform(Xtr), ytr).predict(sc.transform(Xva))
    return accuracy(yva, p), Xtr.shape[1]


def evaluate_config(cfg_prep, splits, ytr, yva):
    cache = config.CACHE_DIR / f"images_{cfg_prep['resize']}.npy"
    mtr, ttr, ptr = extract_handcrafted(cache, splits["train"], cfg_prep)
    mva, _, _ = extract_handcrafted(cache, splits["val"], cfg_prep)
    acc, D = one_nn_val(mtr, mva, ytr, yva, FAMILIES)
    fam_acc = {f: one_nn_val(mtr, mva, ytr, yva, [f])[0] for f in FAMILIES}
    t_img = ptr + sum(ttr[f] for f in FAMILIES if f != "pooled_hog") + (ttr["pooled_hog"] - ttr["hog"])
    return acc, D, t_img, ptr, fam_acc


def run():
    splits = load_splits()
    ytr = np.load(config.FEATURES_DIR / "labels" / "train_labels.npy")
    yva = np.load(config.FEATURES_DIR / "labels" / "val_labels.npy")
    rows = []
    for code, group, change in EXPERIMENTS:
        cfg_prep = {**BASE, **change}
        acc, D, t_img, t_prep, fam = evaluate_config(cfg_prep, splits, ytr, yva)
        rows.append({"experiment": code, "group": group, "configuration": preprocessing.describe(cfg_prep),
                     "changed_step": "-" if not change else ", ".join(f"{k}={v}" for k, v in change.items()),
                     "val_accuracy_1nn": acc, "feature_count": D, "time_per_image_ms": 1000 * t_img,
                     "preprocessing_ms": 1000 * t_prep, **{f"val_acc_{f}": a for f, a in fam.items()},
                     "config": cfg_prep})
        log("stage1", f"{code} {preprocessing.describe(cfg_prep)}", val_acc=acc, D=D, ms=1000 * t_img)

    base_acc = rows[0]["val_accuracy_1nn"]
    chosen, reasons = dict(BASE), []
    for group, key in [("filter", "filter"), ("contrast", "contrast"), ("normalisation", "normalisation"), ("resize", "resize")]:
        g = [r for r in rows if r["group"] == group]
        best = max(g, key=lambda r: r["val_accuracy_1nn"])
        if best["val_accuracy_1nn"] > base_acc:
            chosen[key] = best["config"][key]
            reasons.append(f"{group}: {best['experiment']} ({best['val_accuracy_1nn']:.4f}) > baseline ({base_acc:.4f}) -> keep {best['config'][key]}")
        else:
            reasons.append(f"{group}: best option {best['experiment']} ({best['val_accuracy_1nn']:.4f}) does not beat baseline ({base_acc:.4f}) -> keep {BASE[key]}")

    n_changed = sum(chosen[k] != BASE[k] for k in BASE)
    final = chosen
    if n_changed >= 2:
        acc, D, t_img, t_prep, fam = evaluate_config(chosen, splits, ytr, yva)
        rows.append({"experiment": "X1", "group": "combination check", "configuration": preprocessing.describe(chosen),
                     "changed_step": "all kept changes together", "val_accuracy_1nn": acc, "feature_count": D,
                     "time_per_image_ms": 1000 * t_img, "preprocessing_ms": 1000 * t_prep,
                     **{f"val_acc_{f}": a for f, a in fam.items()}, "config": chosen})
        log("stage1", f"X1 combination {preprocessing.describe(chosen)}", val_acc=acc)
        best_single = max(rows[1:-1], key=lambda r: r["val_accuracy_1nn"])
        if acc < best_single["val_accuracy_1nn"]:
            final = best_single["config"]
            reasons.append(f"combination {acc:.4f} < best single change {best_single['experiment']} ({best_single['val_accuracy_1nn']:.4f}) -> keep only that change")
        else:
            reasons.append(f"combination {acc:.4f} >= best single change ({best_single['val_accuracy_1nn']:.4f}) -> keep the combination")
    elif n_changed == 1:
        reasons.append("only one group improved on the baseline, so the final configuration is that single change (already measured)")
    else:
        reasons.append("no change beat the baseline, so the baseline is kept")

    table = pd.DataFrame([{k: v for k, v in r.items() if k != "config"} for r in rows])
    table.to_csv(config.TABLES_DIR / "table_1_1_preprocessing.csv", index=False)
    final_row = next((r for r in rows[::-1] if r["config"] == final), None)
    config.update_config("preprocessing", SELECTED={**final, "description": preprocessing.describe(final),
                                                     "val_accuracy_1nn": final_row["val_accuracy_1nn"] if final_row else None,
                                                     "decision_log": reasons})
    log("stage1", "final preprocessing selected", config=preprocessing.describe(final), reasons=reasons)
    return table, final


if __name__ == "__main__":
    run()
