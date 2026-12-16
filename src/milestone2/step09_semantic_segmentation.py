"""STEP 09 - Semantic segmentation: DeepLabV3 (MobileNetV3-Large encoder) predicts, for every
pixel, one of the three trimap classes: 0 pet, 1 background, 2 border.

  * Images and masks are 256 x 256 (masks resized with nearest neighbour in step 01).
  * Loss: pixel-wise cross-entropy. Optimiser: AdamW.
  * We try two learning rates and keep the epoch with the best VAL mean IoU.
  * Report: mean IoU, per-class IoU, pixel accuracy on VAL and TEST, training and inference time.

Run:  python -m src.milestone2.step09_semantic_segmentation
"""
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

from src import config
from src.milestone2.step01_prepare_data import (M2_DIR, M2_TABLES, MASK_NAMES, SEED, WEIGHTS_DIR,
                                                PetSegmentation)

torch.set_num_threads(4)

# ---------------- values we chose ----------------
LEARNING_RATES = [1e-3, 3e-4]   # the settings tried on VAL
MAX_EPOCHS = 6                  # epoch budget; the best epoch on VAL is kept
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
N_SEG_CLASSES = 3

SEG_DIR = M2_DIR / "semantic"
SEG_DIR.mkdir(parents=True, exist_ok=True)
PRED_FILE = config.CACHE_DIR / "m2_semantic_test_pred.npy"     # predicted TEST masks (for step 11)


def build_model():
    """DeepLabV3 pretrained on COCO (VOC classes); the last layer is replaced by a 3-class layer."""
    model = deeplabv3_mobilenet_v3_large(weights="DEFAULT")
    model.classifier[4] = torch.nn.Conv2d(256, N_SEG_CLASSES, kernel_size=1)
    model.aux_classifier = None
    return model


def confusion(gt, pred):
    """3x3 pixel confusion matrix (rows = ground truth, columns = prediction)."""
    return np.bincount(gt.ravel() * N_SEG_CLASSES + pred.ravel(),
                       minlength=N_SEG_CLASSES ** 2).reshape(N_SEG_CLASSES, N_SEG_CLASSES)


def scores(cm):
    """IoU per class = TP / (TP + FP + FN); pixel accuracy = correct pixels / all pixels."""
    tp = np.diag(cm)
    iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    return {"mean_iou": float(iou.mean()), "pixel_acc": float(tp.sum() / cm.sum()),
            **{f"iou_{n}": float(v) for n, v in zip(MASK_NAMES, iou)}}


def evaluate(model, split, keep_predictions=False):
    loader = torch.utils.data.DataLoader(PetSegmentation(split), batch_size=32)
    model.eval()
    cm = np.zeros((N_SEG_CLASSES, N_SEG_CLASSES), dtype=np.int64)
    preds = []
    start = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            p = model(x)["out"].argmax(1)
            cm += confusion(y.numpy(), p.numpy())
            if keep_predictions:
                preds.append(p.numpy().astype(np.uint8))
    ms = 1000 * (time.perf_counter() - start) / len(loader.dataset)
    result = {**scores(cm), "inference_ms_per_image": ms}
    return (result, np.concatenate(preds)) if keep_predictions else result


def train(lr):
    torch.manual_seed(SEED)
    model = build_model()
    loader = torch.utils.data.DataLoader(PetSegmentation("train", train=True),
                                         batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.CrossEntropyLoss()
    history = {"lr": lr, "train_loss": [], "val_mean_iou": [], "val_pixel_acc": []}
    best_iou, best_state = -1.0, None
    start = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x)["out"], y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        val = evaluate(model, "val")
        history["train_loss"].append(total / len(loader.dataset))
        history["val_mean_iou"].append(val["mean_iou"])
        history["val_pixel_acc"].append(val["pixel_acc"])
        print(f"  lr {lr} epoch {epoch + 1}: loss {history['train_loss'][-1]:.3f}  VAL mIoU {val['mean_iou']:.3f}")
        if val["mean_iou"] > best_iou:
            best_iou, best_state, history["best_epoch"] = val["mean_iou"], copy.deepcopy(model.state_dict()), epoch + 1
    history["best_val_mean_iou"] = best_iou
    history["train_seconds"] = time.perf_counter() - start
    model.load_state_dict(best_state)
    return model, history


def main(retrain=False):
    out = SEG_DIR / "semantic_results.json"
    if out.exists() and not retrain:
        print("saved result found (use retrain=True to train again)")
        return json.load(open(out))
    trials, best = [], None
    for lr in LEARNING_RATES:
        model, hist = train(lr)
        trials.append(hist)
        if best is None or hist["best_val_mean_iou"] > best[1]["best_val_mean_iou"]:
            best = (model, hist)
    model, hist = best
    torch.save(model.state_dict(), WEIGHTS_DIR / "deeplabv3_semantic.pt")
    val = evaluate(model, "val")
    test, test_pred = evaluate(model, "test", keep_predictions=True)
    np.save(PRED_FILE, test_pred)
    result = {"model": "DeepLabV3-MobileNetV3-Large", "trials": trials,
              "chosen_lr": hist["lr"], "chosen_epoch": hist["best_epoch"],
              "params": sum(p.numel() for p in model.parameters()),
              "train_seconds": sum(t["train_seconds"] for t in trials), "val": val, "test": test}
    json.dump(result, open(out, "w"), indent=2)
    rows = [{"setting": f"lr={t['lr']}, best epoch {t['best_epoch']}", "split": "VAL",
             "mean_iou": t["best_val_mean_iou"], "train_s": t["train_seconds"]} for t in trials]
    for split, r in [("VAL (chosen)", val), ("TEST (chosen)", test)]:
        rows.append({"setting": f"lr={hist['lr']}, epoch {hist['best_epoch']}", "split": split, **r,
                     "train_s": result["train_seconds"]})
    pd.DataFrame(rows).to_csv(M2_TABLES / "table_2_2_semantic_segmentation.csv", index=False)
    print("TEST:", test)
    return result


if __name__ == "__main__":
    main()
