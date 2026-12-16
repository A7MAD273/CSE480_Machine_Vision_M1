"""STAGE 4 - BoVW: SIFT -> k-means vocabulary on TRAIN -> word histograms.

Vocabulary size V chosen on VAL from {100, 200, 500} with 1-NN (Euclidean, TRAIN-standardised),
the same parameter-free scorer used in Stages 1-2, so the choice reflects the features only.
"""
import time

import numpy as np
import pandas as pd

from src import config
from src.milestone1.features import bovw
from src.milestone1.features.feature_builder import save_matrix
from src.milestone1.classification.scaling import Standardizer
from src.milestone1.classification.knn import KNN
from src.milestone1.classification.evaluation import accuracy
from src.milestone1.data.splitting import load_splits
from src.milestone1.reporting.experiment_log import log


def run():
    cfg = config.load("bovw")
    splits = load_splits()
    ys = {s: np.load(config.FEATURES_DIR / "labels" / f"{s}_labels.npy") for s in splits}
    n_images = sum(len(v) for v in splits.values())
    desc, offsets, sift_s = bovw.extract_all_sift(n_images)
    counts = np.diff(offsets)
    log("stage4", "SIFT extracted", total_descriptors=int(len(desc)), mean_per_image=float(counts.mean()),
        zero_keypoint_images=int((counts == 0).sum()))
    sample = bovw.vocabulary_sample(desc, offsets, splits["train"], cfg["MAX_DESCRIPTORS_PER_IMAGE"], cfg["KMEANS_RANDOM_SEED"])
    log("stage4", "vocabulary sample (TRAIN only)", shape=list(sample.shape))
    rows, hists = [], {}
    for V in cfg["VOCABULARY_CANDIDATES"]:
        vocab, t_fit = bovw.fit_vocabulary(sample, V, cfg["KMEANS_RANDOM_SEED"], cfg["KMEANS_MAX_ITER"], cfg["KMEANS_N_INIT"])
        np.save(config.FEATURES_DIR / "vocabularies" / f"vocabulary_V{V}.npy", vocab)
        H, t_enc = {}, {}
        for s in ("train", "val", "test"):
            t = time.perf_counter()
            H[s] = bovw.encode(desc, offsets, splits[s], vocab)
            t_enc[s] = (time.perf_counter() - t) / len(splits[s])
            save_matrix("bovw", f"bovw_V{V}", s, H[s], splits[s], ys[s])
        sc = Standardizer().fit(H["train"])
        acc = accuracy(ys["val"], KNN(1, "euclidean").fit(sc.transform(H["train"]), ys["train"]).predict(sc.transform(H["val"])))
        hists[V] = H
        rows.append({"vocabulary_size": V, "val_accuracy_1nn": acc, "feature_count": V, "kmeans_fit_s": t_fit,
                     "encode_ms_per_image": 1000 * np.mean(list(t_enc.values())),
                     "vocabulary_kb": vocab.nbytes / 1024,
                     "matrix_mb_all_splits": sum(h.nbytes for h in H.values()) / 2 ** 20})
        log("stage4", f"V={V}", val_acc=acc, kmeans_s=t_fit)
    table = pd.DataFrame(rows)
    best = table.sort_values(["val_accuracy_1nn", "vocabulary_size"], ascending=[False, True]).iloc[0]
    V = int(best.vocabulary_size)
    table["selected"] = table.vocabulary_size == V
    table.to_csv(config.TABLES_DIR / "stage4_bovw_vocabulary.csv", index=False)
    for s in ("train", "val", "test"):
        save_matrix("bovw", "bovw", s, hists[V][s], splits[s], ys[s])
    np.save(config.FEATURES_DIR / "vocabularies" / "vocabulary_final.npy",
            np.load(config.FEATURES_DIR / "vocabularies" / f"vocabulary_V{V}.npy"))
    config.update_config("bovw", VOCABULARY_SIZE=V)
    sift_time = float(np.mean(sift_s))
    config.save_json({"sift_time_per_image_s": sift_time,
                      "encode_time_per_image_s": float(best.encode_ms_per_image) / 1000,
                      "kmeans_fit_s": float(best.kmeans_fit_s), "time_per_image_s": sift_time + float(best.encode_ms_per_image) / 1000,
                      "descriptor_matrix_shape": [int(len(desc)), 128], "vocab_sample_shape": list(sample.shape),
                      "mean_keypoints_per_image": float(counts.mean()), "min_keypoints": int(counts.min()),
                      "max_keypoints": int(counts.max()), "zero_keypoint_images": int((counts == 0).sum()),
                      "selected_V": V}, config.COST_DIR / "bovw_meta.json")
    log("stage4", "vocabulary selected", V=V)
    return table


if __name__ == "__main__":
    run()
