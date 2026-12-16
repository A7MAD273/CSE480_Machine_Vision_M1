"""STEP 11 - Compare the pet masks of the semantic model (step 09) and of Mask R-CNN (step 10)
on the same TEST images, and draw the segmentation figures.

Fair comparison: Mask R-CNN predicts the whole animal (pet + border merged), so for BOTH models
we compare the predicted silhouette "pet + border" against the true silhouette "pet + border".
We also report the semantic model's strict pet-class IoU (pet pixels only) from step 09.

Outputs: results/milestone2/tables/table_2_3b_pet_iou_comparison.csv and figures 12-13.

Run:  python -m src.milestone2.step11_compare_segmentation
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.milestone2.step01_prepare_data import IMAGES_FILE, M2_TABLES, MASKS_FILE, split_ids
from src.milestone2.step06_compare_classifiers import FIG_DIR
from src.milestone2.step09_semantic_segmentation import PRED_FILE as SEM_FILE, SEG_DIR
from src.milestone2.step10_instance_segmentation import PRED_FILE as INST_FILE, INST_DIR

N_EXAMPLES = 5


def iou(a, b):
    """Intersection over union of two boolean masks (1.0 when both are empty)."""
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else np.logical_and(a, b).sum() / union


def compare():
    test_ids = split_ids("test")
    gt = np.load(MASKS_FILE, mmap_mode="r")
    sem = np.load(SEM_FILE)                    # 0 pet, 1 background, 2 border
    inst = np.load(INST_FILE)                  # True = pet (from Mask R-CNN)
    per_image = []
    total = {"sem_i": 0, "sem_u": 0, "inst_i": 0, "inst_u": 0}
    for k, image_id in enumerate(test_ids):
        true_pet = np.asarray(gt[image_id]) != 1
        sem_pet = sem[k] != 1
        per_image.append((iou(true_pet, sem_pet), iou(true_pet, inst[k])))
        total["sem_i"] += np.logical_and(true_pet, sem_pet).sum(); total["sem_u"] += np.logical_or(true_pet, sem_pet).sum()
        total["inst_i"] += np.logical_and(true_pet, inst[k]).sum(); total["inst_u"] += np.logical_or(true_pet, inst[k]).sum()
    per_image = np.array(per_image)
    np.save(INST_DIR / "per_image_pet_iou_test.npy", per_image)
    sem_result = json.load(open(SEG_DIR / "semantic_results.json"))
    table = pd.DataFrame([
        {"model": "Semantic (DeepLabV3)", "pet_iou_dataset": total["sem_i"] / total["sem_u"],
         "pet_iou_mean_per_image": per_image[:, 0].mean(),
         "strict_pet_class_iou": sem_result["test"]["iou_pet"]},
        {"model": "Instance (Mask R-CNN)", "pet_iou_dataset": total["inst_i"] / total["inst_u"],
         "pet_iou_mean_per_image": per_image[:, 1].mean(), "strict_pet_class_iou": np.nan},
    ])
    table["images_where_better"] = [(per_image[:, 0] > per_image[:, 1]).sum(),
                                    (per_image[:, 1] > per_image[:, 0]).sum()]
    table.to_csv(M2_TABLES / "table_2_3b_pet_iou_comparison.csv", index=False)
    return table, per_image


def plot_examples(per_image):
    """Image | ground truth | semantic prediction | Mask R-CNN prediction, for a few TEST images."""
    test_ids = split_ids("test")
    images = np.load(IMAGES_FILE, mmap_mode="r")
    gt = np.load(MASKS_FILE, mmap_mode="r")
    sem, inst = np.load(SEM_FILE), np.load(INST_FILE)
    gap = per_image[:, 0] - per_image[:, 1]
    order = np.argsort(gap)
    pick = [order[0], order[len(order) // 3], order[len(order) // 2], order[2 * len(order) // 3], order[-1]]
    fig, axes = plt.subplots(N_EXAMPLES, 4, figsize=(11, 2.8 * N_EXAMPLES))
    for row, k in zip(axes, pick):
        i = test_ids[k]
        row[0].imshow(images[i]); row[0].set_title("image")
        row[1].imshow(gt[i], cmap="viridis", vmin=0, vmax=2); row[1].set_title("ground truth trimap")
        row[2].imshow(sem[k], cmap="viridis", vmin=0, vmax=2); row[2].set_title(f"semantic, pet IoU {per_image[k, 0]:.2f}")
        row[3].imshow(images[i]); row[3].imshow(inst[k], alpha=0.5, cmap="Reds")
        row[3].set_title(f"Mask R-CNN, pet IoU {per_image[k, 1]:.2f}")
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_segmentation_examples.png", dpi=100)
    plt.close(fig)


def plot_curves():
    sem = json.load(open(SEG_DIR / "semantic_results.json"))
    inst = json.load(open(INST_DIR / "instance_results.json"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for t in sem["trials"]:
        e = range(1, len(t["train_loss"]) + 1)
        axes[0].plot(e, t["train_loss"], "--", label=f"TRAIN loss, lr={t['lr']}")
        axes[0].plot(e, t["val_mean_iou"], "-o", label=f"VAL mean IoU, lr={t['lr']}")
    axes[0].set_title("Semantic segmentation (DeepLabV3)")
    for t in inst["trials"]:
        e = range(1, len(t["train_loss"]) + 1)
        axes[1].plot(e, t["train_loss"], "--", label=f"TRAIN loss, lr={t['lr']}")
        axes[1].plot(e, t["val_mask_ap"], "-o", label=f"VAL mask AP, lr={t['lr']}")
    axes[1].set_title("Instance segmentation (Mask R-CNN)")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig13_segmentation_curves.png", dpi=110)
    plt.close(fig)


def main():
    path = M2_TABLES / "table_2_3b_pet_iou_comparison.csv"
    if SEM_FILE.exists() and INST_FILE.exists():
        table, per_image = compare()
        plot_examples(per_image)
    else:
        print("predicted masks not found (they are made by steps 09 and 10); showing the saved table")
        table = pd.read_csv(path)
    plot_curves()
    print(table.round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    main()
