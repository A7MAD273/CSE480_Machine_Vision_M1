"""STAGE 3 - extract and cache the frozen Swin-Tiny embeddings once.

Matrix view: input = 224x224 images of a split; output = X_TRANSFORMER (n_images x 768).
Rows follow the split's image_id order; columns = the 768 channels of the pooled
final-stage representation (a learned, distributed description of the image;
a single column has no hand-made meaning).
"""
import os
import time

import numpy as np

from src import config
from src.milestone1.features import transformer
from src.milestone1.features.feature_builder import save_matrix
from src.milestone1.data.splitting import load_splits
from src.milestone1.reporting.experiment_log import log


def run():
    import torch
    torch.set_num_threads(config.load("experiment")["N_JOBS"])
    splits = load_splits()
    imgs = np.load(config.CACHE_DIR / "images_224.npy", mmap_mode="r")
    model = transformer.build_model()
    info = transformer.describe_model(model)
    try:
        import psutil
        rss0 = psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        rss0 = None
    per = {}
    for split in ("train", "val", "test"):
        ids = splits[split]
        y = np.load(config.FEATURES_DIR / "labels" / f"{split}_labels.npy")
        X, t = transformer.extract(imgs, ids, model)
        save_matrix("transformer", "transformer", split, X, ids, y)
        per[split] = t
        log("stage3", f"transformer {split}", shape=list(X.shape), s_per_img=t)
    try:
        import psutil
        rss1 = psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        rss1 = None
    n = {s: len(splits[s]) for s in splits}
    cfg = config.load("transformer")
    meta = {"backbone": cfg["TRANSFORMER_BACKBONE"], "weights": cfg["PRETRAINED_WEIGHTS"], "weights_url": cfg["WEIGHTS_URL"],
            "feature_layer": cfg["FEATURE_LAYER"], "embedding_dim": 768, **info,
            "weights_file_mb": os.path.getsize(transformer.weights_path()) / 2 ** 20,
            "time_per_image_s": sum(per[s] * n[s] for s in n) / sum(n.values()), "time_per_image_by_split_s": per,
            "process_rss_mb_after": rss1 / 2 ** 20 if rss1 else None,
            "batch_size": cfg["BATCH_SIZE"], "device": "cpu", "torch_threads": torch.get_num_threads()}
    config.save_json(meta, config.COST_DIR / "transformer_meta.json")
    return meta


if __name__ == "__main__":
    run()
