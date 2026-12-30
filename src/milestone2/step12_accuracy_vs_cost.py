"""STEP 12 - Accuracy against cost for every configuration of both milestones, the network
diagrams, and one summary table of Milestone 2.

  * Milestone 1: every feature set with its tuned K-NN (TEST accuracy) against the time to
    classify one image = feature extraction time + K-NN prediction time (Tables 1.2 and 1.5).
  * Milestone 2: the three fine-tuned networks and the tuned network (TEST accuracy) against
    their inference time per image (Table 2.1 and step 08).

Run:  python -m src.milestone2.step12_accuracy_vs_cost
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.milestone2.step01_prepare_data import M2_DIR, M2_TABLES
from src.milestone2.step06_compare_classifiers import FIG_DIR
from src.milestone2.step09_semantic_segmentation import SEG_DIR
from src.milestone2.step10_instance_segmentation import INST_DIR

# feature set name in Table 1.2 -> row name in Table 1.5
M1_COST_ROWS = {"color": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "pooled_hog": "Pooled HOG",
                "handcrafted": "All handcrafted", "transformer": "Swin-T backbone (frozen)",
                "bovw": "BoVW (SIFT + V=100)"}

# readable labels for the cost figure
LABELS = {"K-NN on color": "K-NN on colour", "K-NN on lbp": "K-NN on LBP", "K-NN on glcm": "K-NN on GLCM",
          "K-NN on hog": "K-NN on HOG", "K-NN on pooled_hog": "K-NN on pooled HOG",
          "K-NN on handcrafted": "K-NN on all handcrafted", "K-NN on transformer": "K-NN on frozen Swin-T",
          "K-NN on bovw": "K-NN on BoVW", "convnext_tiny tuned": "ConvNeXt-Tiny, tuned"}

DIAGRAMS = {
    "EfficientNet-B0 (CNN)": ["input 3x224x224", "stem conv 3x3\n(frozen)", "MBConv stages 1-6\n(frozen)",
                              "MBConv stage 7 +\nconv 1x1 (fine-tuned)", "global avg pool\n1280",
                              "dropout + linear\n37 (new head)"],
    "Swin-Tiny (transformer)": ["input 3x224x224", "patch embed 4x4\n(frozen)",
                                "stages 1-3, windowed\nattention (frozen)",
                                "patch merging +\nstage 4 (fine-tuned)", "layer norm +\navg pool 768",
                                "dropout + linear\n37 (new head)"],
    "ConvNeXt-Tiny (choice)": ["input 3x224x224", "stem conv 4x4\n(frozen)",
                               "stages 1-3, 7x7 depth-wise\nconv blocks (frozen)",
                               "downsample +\nstage 4 (fine-tuned)", "avg pool + layer norm\n768",
                               "dropout + linear\n37 (new head)"],
    "DeepLabV3 (semantic)": ["input 3x256x256", "MobileNetV3-Large\nencoder (pretrained)",
                             "ASPP (atrous\nconvolutions)", "conv 1x1 -> 3 classes\n(new)",
                             "upsample x16\nto 256x256", "output 3x256x256\npet / bg / border"],
    "Mask R-CNN (instance)": ["input 3x256x256", "ResNet-50 body\n(frozen, COCO)", "FPN\n(fine-tuned)",
                              "RPN proposals\n(fine-tuned)", "RoI heads: box + class\n2 classes (new)",
                              "mask head 28x28\n2 classes (new)"],
}


def m1_points():
    t12 = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv")
    t15 = pd.read_csv(config.TABLES_DIR / "table_1_5_cost.csv").set_index("item")
    rows = []
    for _, r in t12.iterrows():
        if r["feature_set"] in M1_COST_ROWS:
            ms = t15.loc[M1_COST_ROWS[r["feature_set"]], "time_per_image_ms"] + r["knn_predict_ms_per_image"]
            rows.append({"milestone": "M1", "configuration": f"K-NN on {r['feature_set']}",
                         "test_acc": r["knn_test_acc"], "ms_per_image": ms})
    # ALL = the three methods together, so its extraction time is the sum of the three
    all_ms = sum(t15.loc[n, "time_per_image_ms"] for n in ["All handcrafted", "Swin-T backbone (frozen)", "BoVW (SIFT + V=100)"])
    r = t12[t12["feature_set"] == "all"].iloc[0]
    rows.append({"milestone": "M1", "configuration": "K-NN on ALL", "test_acc": r["knn_test_acc"],
                 "ms_per_image": all_ms + r["knn_predict_ms_per_image"]})
    # mRMR kept only Swin-T columns for every k, so only the Swin-T features must be extracted
    t14 = pd.read_csv(config.TABLES_DIR / "table_1_4_feature_selection.csv")
    for _, r in t14.iterrows():
        rows.append({"milestone": "M1", "configuration": f"K-NN on mRMR k={r['k']}", "test_acc": r["test_acc"],
                     "ms_per_image": t15.loc["Swin-T backbone (frozen)", "time_per_image_ms"] + r["predict_ms_per_image"]})
    return rows


def m2_points():
    t21 = pd.read_csv(M2_TABLES / "table_2_1_classifiers.csv")
    rows = [{"milestone": "M2", "configuration": r["model"], "test_acc": r["test_acc"],
             "ms_per_image": r["inference_ms_per_image"]} for _, r in t21.iterrows() if not r["model"].startswith("M1")]
    final = json.load(open(M2_DIR / "tuned_final.json"))
    rows.append({"milestone": "M2", "configuration": f"{final['model']} tuned", "test_acc": final["test_acc"],
                 "ms_per_image": final["inference_ms_per_image"]})
    return rows


def plot_accuracy_vs_cost(table):
    """Left: every configuration. Right: zoom on the accurate ones, which are too close to label on the left."""
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(13, 6))
    for ax in (full, zoom):
        for m, marker in [("M1", "o"), ("M2", "s")]:
            part = table[table["milestone"] == m]
            ax.scatter(part["ms_per_image"], part["test_acc"], marker=marker, s=60, label={"M1": "Milestone 1 (K-NN on each feature set)", "M2": "Milestone 2 (fine-tuned networks)"}[m])
        ax.set_xlabel("time to classify one image on our CPU (ms)"); ax.set_ylabel("TEST accuracy"); ax.grid(alpha=0.3)
    # (x, y) shift in points and alignment of the labels that would touch each other
    shifts = {"K-NN on hog": (0, 9, "center"), "K-NN on pooled_hog": (0, -17, "center"),
              "K-NN on lbp": (0, 9, "center"), "K-NN on glcm": (0, -17, "center"), "K-NN on color": (0, 9, "center"),
              "K-NN on handcrafted": (0, 9, "center"), "K-NN on bovw": (0, -17, "center"),
              "K-NN on transformer": (8, 5, "left"), "K-NN on mRMR k=100": (8, -10, "left"),
              "ConvNeXt-Tiny (our choice)": (0, 10, "right"), "convnext_tiny tuned": (8, 5, "left"),
              "EfficientNet-B0 (CNN)": (0, -18, "center"), "Swin-Tiny (transformer)": (0, 10, "center"),
              "K-NN on ALL": (0, 10, "center")}
    for _, r in table.iterrows():
        name = r["configuration"]
        dx, dy, ha = shifts.get(name, (8, 4, "left"))
        (zoom if r["test_acc"] > 0.5 else full).annotate(LABELS.get(name, name).replace("K-NN on ", ""), (r["ms_per_image"], r["test_acc"]),
                                                         fontsize=9, xytext=(dx, dy), textcoords="offset points", ha=ha)
    full.set_xscale("log"); full.set_ylim(0, 1); full.set_title("Every configuration (log time scale)"); full.legend(loc="center left")
    zoom.set_xlim(15, 80); zoom.set_ylim(0.73, 0.96); zoom.set_title("Zoom on the accurate configurations")
    fig.suptitle("Accuracy against cost, every configuration of both milestones")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig14_accuracy_vs_cost.png", dpi=120)
    plt.close(fig)


def plot_diagrams():
    fig, axes = plt.subplots(len(DIAGRAMS), 1, figsize=(15, 2.0 * len(DIAGRAMS)))
    for ax, (title, blocks) in zip(axes, DIAGRAMS.items()):
        ax.set_xlim(0, len(blocks)); ax.set_ylim(0, 1); ax.axis("off"); ax.set_title(title, loc="left")
        for i, text in enumerate(blocks):
            color = "#cfe3f7" if "frozen" in text else "#f9d9b6" if "new" in text else "#d6f0d0"
            ax.text(i + 0.45, 0.5, text, ha="center", va="center", fontsize=8,
                    bbox=dict(boxstyle="round", fc=color, ec="grey"))
            if i < len(blocks) - 1:
                ax.annotate("", (i + 0.98, 0.5), (i + 0.9, 0.5), arrowprops=dict(arrowstyle="->"))
    fig.text(0.01, 0.005, "blue = frozen pretrained, green = pretrained and fine-tuned / no weights, orange = new layers", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig15_network_diagrams.png", dpi=110)
    plt.close(fig)


def summary():
    sem = json.load(open(SEG_DIR / "semantic_results.json"))
    inst = json.load(open(INST_DIR / "instance_results.json"))
    final = json.load(open(M2_DIR / "tuned_final.json"))
    t21 = pd.read_csv(M2_TABLES / "table_2_1_classifiers.csv")
    return {"best_untuned": t21.loc[t21["val_acc"].idxmax(), "model"],
            "tuned_test_acc": final["test_acc"], "tuned_test_f1": final["test_f1"],
            "semantic_test_mean_iou": sem["test"]["mean_iou"], "semantic_test_pixel_acc": sem["test"]["pixel_acc"],
            "instance_test_mask_ap": inst["test"]["mask_ap"], "instance_test_box_ap": inst["test"]["box_ap"]}


def main():
    table = pd.DataFrame(m1_points() + m2_points())
    table.to_csv(M2_TABLES / "table_2_5_accuracy_vs_cost.csv", index=False)
    plot_accuracy_vs_cost(table)
    plot_diagrams()
    s = summary()
    json.dump(s, open(M2_DIR / "milestone2_summary.json", "w"), indent=2)
    print(table.round(3).to_string(index=False))
    print(s)
    return table


if __name__ == "__main__":
    main()
