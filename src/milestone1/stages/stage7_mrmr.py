"""STAGE 7 - run mRMR on X_ALL (TRAIN) for k in {20, 50, 100}, save the selected matrices."""
import numpy as np

from src import config
from src.milestone1.features.feature_builder import load_matrix
from src.milestone1.selection.feature_selection import mrmr_select, package_info
from src.milestone1.reporting.experiment_log import log


def run():
    d = config.read_json(config.FEATURES_DIR / "feature_dictionary.json")
    names = [c["name"] for c in d["columns"]]
    fam = np.array([c["family"] for c in d["columns"]]); meth = np.array([c["method"] for c in d["columns"]])
    Xtr, ids_tr, ytr = load_matrix("all", "train")
    out = {"package": package_info(), "runs": {}}
    for k in config.load("experiment")["MRMR_K_VALUES"]:
        idx, dt = mrmr_select(Xtr, ytr, k, names)
        for s in ("train", "val", "test"):
            X, _, _ = load_matrix("all", s)
            (config.FEATURES_DIR / "mrmr").mkdir(exist_ok=True, parents=True)
            np.save(config.FEATURES_DIR / "mrmr" / f"mrmr{k}_{s}_X.npy", X[:, idx].astype(np.float32))  # ORIGINAL values
        np.save(config.FEATURES_DIR / "mrmr" / f"mrmr{k}_indices.npy", idx)
        out["runs"][k] = {"selection_time_s": dt, "indices": idx.tolist(), "names": [names[i] for i in idx],
                          "per_method": {m: int((meth[idx] == m).sum()) for m in ("handcrafted", "transformer", "bovw")},
                          "per_family": {f: int((fam[idx] == f).sum()) for f in d["order_of_all"]},
                          "shape_train": [len(ids_tr), len(idx)]}
        log("stage7", f"mRMR k={k}", seconds=dt, **out["runs"][k]["per_method"])
    config.save_json(out, config.METRICS_DIR / "mrmr_selection.json")
    return out


if __name__ == "__main__":
    run()
