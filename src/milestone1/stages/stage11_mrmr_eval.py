"""STAGE 11 - evaluate the mRMR subsets of ALL (k = 20, 50, 100).

Classifier = the K-NN setting chosen for ALL in Table 1.3 (not re-tuned), features =
original values of the selected columns, standardised with TRAIN statistics.
k is chosen on VAL (highest VAL accuracy, ties -> smaller k); TEST is reported for all
three only as a record, the decision uses VAL.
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


def run():
    chosen = config.read_json(config.METRICS_DIR / "knn_chosen_settings.json")["all"]
    sel = config.read_json(config.METRICS_DIR / "mrmr_selection.json")
    rows = []
    for k in config.load("experiment")["MRMR_K_VALUES"]:
        name = f"mrmr{k}"
        Xtr, _, ytr = load_matrix(name, "train"); Xva, _, yva = load_matrix(name, "val"); Xte, _, yte = load_matrix(name, "test")
        sc = Standardizer().fit(Xtr)
        knn = KNN(chosen["K"], chosen["distance"]).fit(sc.transform(Xtr), ytr)
        pva = knn.predict(sc.transform(Xva))
        t = time.perf_counter(); pte = knn.predict(sc.transform(Xte)); tp = (time.perf_counter() - t) / len(Xte)
        nn = KNN(1, "euclidean").fit(sc.transform(Xtr), ytr)
        r = sel["runs"][str(k)]
        rows.append({"k": k, "knn_setting": f"K={chosen['K']}, {chosen['distance']}",
                     "val_acc": accuracy(yva, pva), "val_f1": macro_f1(yva, pva, 37),
                     "test_acc": accuracy(yte, pte), "test_f1": macro_f1(yte, pte, 37),
                     "nn1_val_acc": accuracy(yva, nn.predict(sc.transform(Xva))),
                     "selection_time_s": r["selection_time_s"], "predict_ms_per_image": 1000 * tp,
                     **{f"n_{m}": v for m, v in r["per_method"].items()},
                     **{f"n_{f}": v for f, v in r["per_family"].items() if f not in ("transformer", "bovw")}})
        np.save(config.METRICS_DIR / f"cm_{name}_knn_test.npy", confusion_matrix(yte, pte, 37))
        np.save(config.PRED_DIR / f"{name}_knn_test_pred.npy", pte)
        log("stage11", f"mRMR k={k}", val=rows[-1]["val_acc"], test=rows[-1]["test_acc"])
    t = pd.DataFrame(rows)
    best = t.sort_values(["val_acc", "k"], ascending=[False, True]).iloc[0]
    t["chosen_on_val"] = t.k == best.k
    t.to_csv(config.TABLES_DIR / "table_1_4_feature_selection.csv", index=False)
    return t


if __name__ == "__main__":
    run()
