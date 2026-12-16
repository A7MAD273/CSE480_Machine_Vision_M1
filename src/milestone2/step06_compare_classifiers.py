"""STEP 06 - Table 2.1: compare the three fine-tuned networks with the best Milestone 1 K-NN.

Reads the results of steps 03-05 and of Milestone 1 (results/milestone1/tables/table_1_2 and table_1_5),
writes results/milestone2/tables/table_2_1_classifiers.csv and draws:
  * training / validation curves of every network,
  * the TEST confusion matrix of every network.

Run:  python -m src.milestone2.step06_compare_classifiers
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.milestone2.step01_prepare_data import M2_FIGURES, M2_TABLES
from src.milestone2.step02_training_loop import CLS_DIR, load_result

MODELS = {"efficientnet_b0": "EfficientNet-B0 (CNN)",
          "swin_t": "Swin-Tiny (transformer)",
          "convnext_tiny": "ConvNeXt-Tiny (our choice)"}
FIG_DIR = M2_FIGURES


def best_knn_row():
    """Best Milestone 1 result on VAL: K-NN on the frozen Swin-T features."""
    t12 = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv")
    best = t12.loc[t12["knn_val_acc"].idxmax()]
    t15 = pd.read_csv(config.TABLES_DIR / "table_1_5_cost.csv")
    extract_ms = t15.loc[t15["item"].str.startswith("Swin"), "time_per_image_ms"].iloc[0]
    n_train = 2944
    return {"model": f"M1 best: K-NN on {best['feature_set']} features (K={best['knn_K']}, {best['knn_distance']})",
            "val_acc": best["knn_val_acc"], "val_f1": best["knn_val_f1"],
            "test_acc": best["knn_test_acc"], "test_f1": best["knn_test_f1"],
            "params_total_M": 27.5, "params_trainable_M": 0.0, "size_mb": 110.0,
            "train_minutes": extract_ms * n_train / 60000,      # 'training' = extracting TRAIN features
            "inference_ms_per_image": extract_ms + best["knn_predict_ms_per_image"]}


def build_table():
    rows = []
    for name, label in MODELS.items():
        r = load_result(name)
        rows.append({"model": label, "val_acc": r["val_acc"], "val_f1": r["val_f1"],
                     "test_acc": r["test_acc"], "test_f1": r["test_f1"],
                     "params_total_M": r["params_total"] / 1e6,
                     "params_trainable_M": r["params_trainable"] / 1e6, "size_mb": r["size_mb"],
                     "train_minutes": r["train_seconds"] / 60,
                     "inference_ms_per_image": r["inference_ms_per_image"],
                     "chosen_lr": r["chosen_settings"]["lr"], "trials": len(r["trials"])})
    rows.append(best_knn_row())
    table = pd.DataFrame(rows)
    table.to_csv(M2_TABLES / "table_2_1_classifiers.csv", index=False)
    return table


def plot_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, label) in zip(axes, MODELS.items()):
        r = load_result(name)
        for t in r["trials"]:
            epochs = range(1, len(t["val_acc"]) + 1)
            ax.plot(epochs, t["train_acc"], "--", label=f"TRAIN acc, lr={t['settings']['lr']}")
            ax.plot(epochs, t["val_acc"], "-o", label=f"VAL acc, lr={t['settings']['lr']}")
        ax.set_title(label); ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_classifier_curves.png", dpi=120)
    plt.close(fig)


def plot_confusions():
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (name, label) in zip(axes, MODELS.items()):
        cm = np.load(CLS_DIR / f"cm_{name}_test.npy")
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{label} - TEST"); ax.set_xlabel("predicted breed"); ax.set_ylabel("true breed")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_classifier_confusions.png", dpi=110)
    plt.close(fig)


def main():
    table = build_table()
    plot_curves()
    plot_confusions()
    print(table[["model", "val_acc", "test_acc", "test_f1", "params_total_M", "train_minutes",
                 "inference_ms_per_image"]].round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    main()
