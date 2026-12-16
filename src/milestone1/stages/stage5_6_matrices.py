"""STAGES 5-6 - build X_ALL = [X_HANDCRAFTED | X_TRANSFORMER | X_BOVW] and the feature dictionary.

Horizontal concatenation adds COLUMNS: the number of rows (images) stays the same and
row i of every block must be the same image. concat_checked refuses to glue matrices
whose image-id lists differ, and validate_matrix checks shape, ids, labels and NaN/Inf.
"""
import numpy as np

from src import config
from src.milestone1.features import feature_dictionary
from src.milestone1.features.feature_builder import load_matrix, save_matrix, concat_checked, validate_matrix
from src.milestone1.data.splitting import load_splits
from src.milestone1.reporting.experiment_log import log

SETS = ["color", "lbp", "glcm", "hog", "pooled_hog", "handcrafted", "transformer", "bovw"]


def run():
    splits = load_splits()
    report = {}
    for s in ("train", "val", "test"):
        parts = {n: load_matrix(n, s) for n in ("handcrafted", "transformer", "bovw")}
        Xall = concat_checked([parts[n][0] for n in parts], [parts[n][1] for n in parts])
        ids, y = parts["handcrafted"][1], parts["handcrafted"][2]
        save_matrix("all", "all", s, Xall, ids, y)
        report[s] = {}
        for n in SETS + ["all"]:
            X, i, yy = load_matrix(n, s)
            report[s][n] = {"shape": list(X.shape), **validate_matrix(X, i, yy, splits[s])}
        log("stage5", f"ALL {s}", shape=list(Xall.shape))
    d = feature_dictionary.build()
    errs = feature_dictionary.validate(d)
    report["dictionary_errors"] = errs
    report["dictionary_columns"] = len(d["columns"])
    config.save_json(report, config.METRICS_DIR / "stage5_matrix_validation.json")
    assert not errs, errs
    bad = [(s, n) for s in ("train", "val", "test") for n, r in report[s].items() if not all(v for k, v in r.items() if k != "shape")]
    assert not bad, bad
    log("stage6", "feature dictionary built and validated", n_columns=len(d["columns"]))
    return report


if __name__ == "__main__":
    run()
