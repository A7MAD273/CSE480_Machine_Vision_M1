"""STAGE 12 - cost analysis (Table 1.5). Only measured values; the hardware is read from
the machine that ran the experiments.

Rows
  * feature extraction (each handcrafted family, all handcrafted, Swin-T, BoVW):
      time per image (measured during extraction), memory = size of the float32 feature
      matrices of all 7,349 images (+ model weights / vocabulary where relevant)
  * mRMR at k = 20, 50, 100: selection time (measured), memory of the selected matrices,
      K-NN prediction time per TEST image
  * K-NN at K = 1, 3, 5, 9, 15 on ALL (both distances): prediction time per TEST image
      (distance computation + neighbour search + vote), measured here, best of 3 runs.
"""
import time

import numpy as np
import pandas as pd

from src import config
from src.milestone1.features.feature_builder import load_matrix
from src.milestone1.classification.scaling import Standardizer
from src.milestone1.classification.knn import KNN
from src.milestone1.reporting.experiment_log import hardware


def _mb(name):
    return sum(np.load(config.FEATURES_DIR / ("mrmr" if name.startswith("mrmr") else
                                              {"transformer": "transformer", "bovw": "bovw", "all": "all"}.get(name, "handcrafted"))
                       / f"{name}_{s}_X.npy", mmap_mode="r").nbytes for s in ("train", "val", "test")) / 2 ** 20


def _predict_time(X_tr, y_tr, X_te, K, dist, reps=3):
    knn = KNN(K, dist).fit(X_tr, y_tr)
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter(); knn.predict(X_te); best = min(best, time.perf_counter() - t)
    return best / len(X_te)


def run():
    hw = hardware()
    hw_txt = f"{hw.get('cpu_model', hw['processor'])}, {hw['logical_cpus']} logical CPUs, {hw.get('ram_gb','?')} GB RAM, GPU: {hw['gpu']}"
    hc = config.read_json(config.COST_DIR / "handcrafted_extraction_time.json")
    tr = config.read_json(config.COST_DIR / "transformer_meta.json")
    bv = config.read_json(config.COST_DIR / "bovw_meta.json")
    t12 = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set")
    rows = []
    label = {"color": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "pooled_hog": "Pooled HOG"}
    for f in ["color", "lbp", "glcm", "hog", "pooled_hog"]:
        rows.append({"category": "feature extraction", "item": label[f],
                     "time_per_image_ms": 1000 * (hc["time_per_image_s"][f] + hc["preprocessing_per_image_s"]),
                     "memory_mb": _mb(f), "memory_note": "feature matrices, 7,349 images, float32",
                     "selection_time_s": None, "predict_ms_per_image": t12.loc[f, "knn_predict_ms_per_image"]})
    rows.append({"category": "feature extraction", "item": "All handcrafted",
                 "time_per_image_ms": 1000 * hc["handcrafted_total_per_image_s"], "memory_mb": _mb("handcrafted"),
                 "memory_note": "feature matrices", "selection_time_s": None,
                 "predict_ms_per_image": t12.loc["handcrafted", "knn_predict_ms_per_image"]})
    rows.append({"category": "feature extraction", "item": "Swin-T backbone (frozen)",
                 "time_per_image_ms": 1000 * tr["time_per_image_s"], "memory_mb": _mb("transformer") + tr["weights_file_mb"],
                 "memory_note": f"feature matrices + {tr['weights_file_mb']:.0f} MB weights ({tr['n_parameters']/1e6:.1f} M params); process RSS {tr['process_rss_mb_after']:.0f} MB",
                 "selection_time_s": None, "predict_ms_per_image": t12.loc["transformer", "knn_predict_ms_per_image"]})
    voc_mb = np.load(config.FEATURES_DIR / "vocabularies" / "vocabulary_final.npy").nbytes / 2 ** 20
    sift_mb = bv["descriptor_matrix_shape"][0] * 128 / 2 ** 20
    rows.append({"category": "feature extraction", "item": f"BoVW (SIFT + V={bv['selected_V']})",
                 "time_per_image_ms": 1000 * bv["time_per_image_s"], "memory_mb": _mb("bovw") + voc_mb,
                 "memory_note": f"histograms + vocabulary; SIFT descriptor cache {sift_mb:.0f} MB (uint8); k-means fit {bv['kmeans_fit_s']:.1f} s once",
                 "selection_time_s": None, "predict_ms_per_image": t12.loc["bovw", "knn_predict_ms_per_image"]})
    sel = config.read_json(config.METRICS_DIR / "mrmr_selection.json")
    t14 = pd.read_csv(config.TABLES_DIR / "table_1_4_feature_selection.csv").set_index("k")
    for k in config.load("experiment")["MRMR_K_VALUES"]:
        rows.append({"category": "mRMR", "item": f"mRMR k={k}", "time_per_image_ms": None, "memory_mb": _mb(f"mrmr{k}"),
                     "memory_note": "selected matrices (all splits)", "selection_time_s": sel["runs"][str(k)]["selection_time_s"],
                     "predict_ms_per_image": t14.loc[k, "predict_ms_per_image"]})
    Xtr, _, ytr = load_matrix("all", "train"); Xte, _, _ = load_matrix("all", "test")
    sc = Standardizer().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    for K in [1] + config.load("experiment")["KNN_K_VALUES"]:
        for dist in ("euclidean", "cosine"):
            rows.append({"category": "K-NN on ALL", "item": f"K={K}, {dist}", "time_per_image_ms": None,
                         "memory_mb": (Xtr.nbytes) / 2 ** 20, "memory_note": "stored TRAIN matrix (standardised)",
                         "selection_time_s": None, "predict_ms_per_image": 1000 * _predict_time(Xtr, ytr, Xte, K, dist)})
    t = pd.DataFrame(rows)
    t["hardware"] = hw_txt
    t.to_csv(config.TABLES_DIR / "table_1_5_cost.csv", index=False)
    config.save_json(hw, config.COST_DIR / "hardware.json")
    return t


if __name__ == "__main__":
    run()
