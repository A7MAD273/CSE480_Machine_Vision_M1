"""Milestone 1 report: report/milestone1_report_source.md -> HTML -> PDF (headless Chromium).

All numbers come from the result files (passed in as `data` by build_outputs, or read by `load_data()` when this
module is run on its own: `python -m src.reporting.report`).

Layout (academic style): cover page, summary and objectives, table of contents, list of figures, list of tables,
numbered sections, numbered figure and table captions, references and an appendix. Page numbers in the table of
contents and in the lists are filled in by a second rendering pass that reads the first PDF.

Authoring conventions in the markdown source:
  ![caption](../results/figures/x.png)   -> "Figure n: caption"
  a paragraph "Table: caption" right after a table -> "Table n: caption"
"""
import json
import re
import subprocess
from pathlib import Path

import markdown
import numpy as np
import pandas as pd

from src import config

R = config.ROOT / "report"
FIG = "../results/figures"

# Team members shown on the cover and in Section 7. Add the other members here (name, ID).
TEAM_NAME = "Team 29"
TEAM = [("Ahmed Khaled Mohamed Abdellfattah", "23P0364"), ("Mohamed Ashraf Salem", "23P0377"),
        ("Omar Kashef", "23P0298"), ("Tervina Samir", "23P0363")]
# what each member implemented and can explain (same order as TEAM)
CONTRIB = [
    {"Work": ["Dataset and stratified splits", "1-NN and K-NN (Euclidean and cosine distances, standardisation)",
              "Accuracy, macro-F1 and confusion matrices", "Final results and cost analysis", "Tables 1.2, 1.3 and 1.5"],
     "Notebooks": ["notebooks/01_dataset_exploration.ipynb", "notebooks/07_classification.ipynb",
                   "notebooks/08_final_results.ipynb", "notebooks/demo_reproduce_table_1_3.ipynb"],
     "Code": ["src/data/dataset.py", "src/data/splitting.py", "src/data/download_data.py", "src/classification/knn.py",
              "src/classification/distances.py", "src/classification/scaling.py", "src/classification/evaluation.py",
              "src/analysis/cost_analysis.py", "src/analysis/analysis_val_test_gap.py", "src/stages/stage0_data.py",
              "src/stages/stage8_10_classification.py", "src/main.py", "src/config.py"],
     "Tests": ["tests/test_dataset.py", "tests/test_knn.py", "tests/test_distances.py"]},
    {"Work": ["SIFT bag of visual words and vocabulary-size search", "Feature matrices and feature dictionary"],
     "Notebooks": ["notebooks/05_bovw.ipynb"],
     "Code": ["src/features/bovw.py", "src/features/feature_builder.py", "src/features/feature_dictionary.py",
              "src/stages/stage4_bovw.py", "src/stages/stage5_6_matrices.py"],
     "Tests": ["tests/test_bovw.py", "tests/test_matrices.py"]},
    {"Work": ["GLCM texture features", "Frozen Swin-T feature extraction"],
     "Notebooks": ["notebooks/04_transformer.ipynb"],
     "Code": ["src/features/handcrafted/glcm.py", "src/features/transformer.py", "src/stages/stage3_transformer.py"],
     "Tests": ["tests/test_glcm.py"]},
    {"Work": ["Preprocessing from scratch", "Colour, LBP, HOG and pooled HOG descriptors and their parameter search on VAL",
              "mRMR feature selection", "Tables 1.1 and 1.4"],
     "Notebooks": ["notebooks/02_preprocessing.ipynb", "notebooks/03_handcrafted_features.ipynb", "notebooks/06_mrmr.ipynb"],
     "Code": ["src/preprocessing/preprocessing.py", "src/features/handcrafted/color_features.py", "src/features/handcrafted/lbp.py",
              "src/features/handcrafted/hog.py", "src/features/handcrafted/pooled_hog.py", "src/selection/feature_selection.py",
              "src/stages/stage1_preprocessing.py", "src/stages/stage2_handcrafted.py", "src/stages/stage7_mrmr.py",
              "src/stages/stage11_mrmr_eval.py"],
     "Tests": ["tests/test_preprocessing.py", "tests/test_color.py", "tests/test_lbp.py", "tests/test_hog.py"]},
]


def _contrib_cell(c):
    """One table cell: a bullet list per group (work, notebooks, code, tests)."""
    out = ""
    for key, items in c.items():
        lis = "".join(f"<li>{x}</li>" if key == "Work" else f"<li><code>{x}</code></li>" for x in items)
        out += f"<b>{key}</b><ul>{lis}</ul>"
    return out

TEAM_SIZE = len(TEAM)

PARAM = {"rgb_bins": "RGB bins", "hue_bins": "hue bins", "lbp_PR": "(P, R)", "lbp_grid": "grid", "glcm_levels": "grey levels",
         "glcm_distances": "distances", "hog_cell": "cell size", "hog_bins": "orientation bins", "pool_grid": "pooling grid"}
LBL = {"color": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "pooled_hog": "Pooled HOG", "handcrafted": "All handcrafted",
       "transformer": "Swin-T backbone", "bovw": "BoVW", "all": "ALL"}


def _p(v, d=1):
    return f"{100 * v:.{d}f} %"


def _tbl(rows, cols, fmt=None):
    fmt = fmt or {}
    h = "| " + " | ".join(t for _, t in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        h += "| " + " | ".join(str(fmt[k](r[k]) if k in fmt and r[k] is not None else ("–" if r[k] is None else r[k])) for k, _ in cols) + " |\n"
    return h


# ------------------------------------------------------------------ data
def load_data():
    """The subset of build_outputs.build_data() that the report needs, read straight from the result files."""
    def csv(name):
        return json.loads(pd.read_csv(config.TABLES_DIR / name).to_json(orient="records"))
    rj = config.read_json
    return {
        "stage0": rj(config.METRICS_DIR / "stage0_dataset.json"), "distribution": csv("dataset_breed_distribution.csv"),
        "t11": csv("table_1_1_preprocessing.csv"), "prep_cfg": config.load("preprocessing"), "feature_cfg": config.load("feature"),
        "bovw_cfg": config.load("bovw"), "dataset_cfg": config.load("dataset"), "tuning": csv("stage2_descriptor_tuning.csv"),
        "hc_cost": rj(config.COST_DIR / "handcrafted_extraction_time.json"), "tr_meta": rj(config.COST_DIR / "transformer_meta.json"),
        "bovw_meta": rj(config.COST_DIR / "bovw_meta.json"), "bovw_table": csv("stage4_bovw_vocabulary.csv"),
        "t12": csv("table_1_2_feature_sets.csv"), "t13": csv("table_1_3_knn_grid.csv"), "t14": csv("table_1_4_feature_selection.csv"),
        "t15": csv("table_1_5_cost.csv"), "mrmr": rj(config.METRICS_DIR / "mrmr_selection.json"),
        "gap": rj(config.METRICS_DIR / "val_test_gap_analysis.json"), "hardware": rj(config.COST_DIR / "hardware.json"),
        "dict_schema": rj(config.FEATURES_DIR / "feature_dictionary.json")["schema"],
    }


def _confusions(fs, D, n=5):
    """Largest off-diagonal TEST confusions and the share of errors that stay within the species."""
    C = np.load(config.METRICS_DIR / f"cm_{fs}_knn_test.npy").astype(int)
    names = json.load(open(config.DATA_DIR / "breeds.json"))["label_to_breed"]
    species = {r["label"]: r["species"] for r in D["distribution"]}
    acc = np.trace(C) / C.sum()
    E = C.copy(); np.fill_diagonal(E, 0)
    same = np.array([[species[i] == species[j] for j in range(len(names))] for i in range(len(names))])
    within = E[same].sum() / E.sum()
    # share expected if the wrong class were picked uniformly among the other 36 breeds
    n_sp = {s: sum(v == s for v in species.values()) for s in set(species.values())}
    chance = sum(C[i].sum() * (n_sp[species[i]] - 1) / (len(names) - 1) for i in range(len(names))) / C.sum()
    flat = np.argsort(-E.ravel())[:n]
    pairs = ", ".join(f"{names[i].replace('_', ' ')} → {names[j].replace('_', ' ')} ({E[i, j]})" for i, j in zip(*np.unravel_index(flat, E.shape)))
    return acc, within, chance, pairs


def _others(D):
    T12 = {r["feature_set"]: r for r in D["t12"]}
    parts = []
    for fs in ("color", "lbp", "glcm", "hog", "pooled_hog"):
        acc, within, chance, _ = _confusions(fs, D)
        parts.append(f"{LBL[fs]} {_p(acc)} ({_p(within, 0)})")
    return ("The single handcrafted families show the same picture as all handcrafted features together: errors spread over all breeds, and "
            "only HOG, the strongest family, shows a faint diagonal. Accuracy on TEST and, in brackets, the share of errors that stay within the species are: " + "; ".join(parts) +
            f". The chance level for that share is about {_p(_confusions('color', D)[2], 0)}, so each family carries a little cat-versus-dog "
            "information but almost none about the breed, which matches their 5 to 9 % accuracy in Table 1.2.")


# ------------------------------------------------------------------ content
def _markdown(D):
    T12 = {r["feature_set"]: r for r in D["t12"]}
    sel = D["prep_cfg"]["SELECTED"]; FC = D["feature_cfg"]; TM = D["tr_meta"]; BM = D["bovw_meta"]; PC = D["prep_cfg"]
    S0 = D["stage0"]; k14 = next(r for r in D["t14"] if r["chosen_on_val"])
    T11 = {r["experiment"]: r for r in D["t11"]}
    hwd = D["hardware"]; hw = D["t15"][0]["hardware"]
    pc = lambda v: _p(v)
    ratio = T12["transformer"]["knn_test_acc"] / T12["handcrafted"]["knn_test_acc"]
    dist = pd.DataFrame(D["distribution"])
    n_cat = int((dist.species == "cat").sum()); n_dog = int((dist.species == "dog").sum())
    tun = pd.DataFrame(D["tuning"])
    rng = tun.groupby(["family", "parameter"]).val_accuracy_1nn.agg(["min", "max"])
    big = (rng["max"] - rng["min"]).idxmax(); big_lo = tun[(tun.family == big[0]) & (tun.parameter == big[1])].sort_values("val_accuracy_1nn").iloc[0]
    small = (rng["max"] - rng["min"]).sort_values()
    se = 100 * np.sqrt(T11["B0"]["val_accuracy_1nn"] * (1 - T11["B0"]["val_accuracy_1nn"]) / S0["counts"]["val"])
    cm = {s: _confusions(s, D) for s in ("transformer", "handcrafted", "bovw", "all")}
    t13 = pd.DataFrame(D["t13"])
    grid = [(K, d) for d in ("euclidean", "cosine") for K in (3, 5, 9, 15)]

    def t13_row(fs):
        g = t13[t13.feature_set == fs]
        cells = []
        for K, d in grid:
            r = g[(g.K == K) & (g.distance == d)].iloc[0]
            v = f"{100 * r.val_acc:.2f}"
            cells.append(f"**{v}**" if r.chosen else v)
        c = g[g.chosen].iloc[0]
        return f"| {LBL[fs]} | " + " | ".join(cells) + f" | K = {int(c.K)}, {c.distance} | {_p(c.test_acc_chosen_only, 2)} |\n"

    tb = D["bovw_table"]
    gap = D["gap"]
    md = {}

    md["summary"] = f"""## Summary
This report presents Milestone 1 of the CSE480 Machine Vision project, in which the 37 breeds of the Oxford-IIIT Pet dataset
(7,349 images) are classified with three feature extraction methods and nearest-neighbour classifiers written from scratch.
The frozen **Swin-Tiny backbone** is by far the best representation: **{pc(T12['transformer']['knn_test_acc'])} TEST accuracy**
({pc(T12['transformer']['knn_test_f1'])} macro-F1) with K = {T12['transformer']['knn_K']} and the cosine distance, from 768 features.
All handcrafted descriptors together (colour, LBP, GLCM, HOG, pooled HOG; {T12['handcrafted']['feature_count']} features) reach
{pc(T12['handcrafted']['knn_test_acc'])}, and the bag of visual words (V = {D['bovw_cfg']['VOCABULARY_SIZE']}) {pc(T12['bovw']['knn_test_acc'])}; chance is {_p(1 / 37)}.
Concatenating everything (ALL, {T12['all']['feature_count']} features) *lowers* accuracy to {pc(T12['all']['knn_test_acc'])} because the weak columns dominate
the distance; mRMR with k = {k14['k']} recovers {pc(k14['test_acc'])} using transformer columns only.

**Main finding.** For fine-grained breed recognition with a distance-based classifier, learned features beat every handcrafted
descriptor by a factor of about {ratio:.0f}, and adding weak features to a K-NN is harmful unless they are selected.
A secondary finding is that VAL over-estimates handcrafted features, because the official trainval/test lists are blocks of
consecutive photos (Section 5.7).

| Feature set | Features | TEST accuracy (tuned K-NN) | TEST macro-F1 |
|---|---|---|---|
""" + "".join(f"| {LBL[s]} | {T12[s]['feature_count']} | {pc(T12[s]['knn_test_acc'])} | {pc(T12[s]['knn_test_f1'])} |\n" for s in LBL) + """
Table: Main results on TEST (K and distance chosen on VAL)

### Objectives
- Choose preprocessing steps and justify them by their measured effect on the features.
- Implement colour statistics, LBP, GLCM and HOG from scratch and document every feature in a feature dictionary.
- Extract features from a frozen pretrained transformer backbone and build a bag-of-visual-words representation.
- Select features from the concatenated matrix with mRMR and interpret the selected features.
- Implement 1-NN and K-NN from scratch and tune K and the distance with a grid search on VAL.
- Run leakage-free experiments with fixed splits and seeds, and report the cost of every method honestly.
"""

    md["body"] = f"""## 1 Data and Splits
### 1.1 Dataset
The Oxford-IIIT Pet dataset [1] contains 7,349 images of 37 breeds ({n_cat} cat and {n_dog} dog breeds). It was downloaded from the fast.ai
S3 mirror of the official archive (identical `images/` and `annotations/`). {S0['validation']['modes'].get('RGBA', 0)} RGBA images are converted to RGB;
no image is unreadable or dropped. Image sizes vary from {S0['validation']['width']['min']}×{S0['validation']['height']['min']} to
{S0['validation']['width']['max']}×{S0['validation']['height']['max']} pixels.

![One example image from every third breed]({FIG}/dataset_examples.png)

The examples show why the task is fine-grained: the pets appear in very different poses, scales, backgrounds and lighting, while
neighbouring breeds differ only in details of the coat, ears or face. A descriptor therefore has to ignore large nuisance variation
and still capture small differences in texture and shape.

### 1.2 Splits and index files
- **TEST** is the official `test.txt` ({S0['counts']['test']} images) and was never used for any decision.
- The official `trainval.txt` ({S0['counts']['train'] + S0['counts']['val']} images) is split **stratified by breed** with seed
  {D['dataset_cfg']['RANDOM_SEED']} and VAL ratio {D['dataset_cfg']['VAL_RATIO']}: **TRAIN = {S0['counts']['train']}**, **VAL = {S0['counts']['val']}**
  (VAL share per breed {_p(S0['val_share_per_breed']['min'])} to {_p(S0['val_share_per_breed']['max'])}).
- The index files `data/splits/train_indices.npy`, `val_indices.npy` and `test_indices.npy` hold the sorted `image_id`s (0 to 7348, defined in
  `data/dataset_index.csv`). They are created once and every stage loads them. Every feature matrix stores its rows in exactly this order
  (`features/image_ids/<split>_image_ids.npy`, labels in `features/labels/`).

| Split | Source | Images | Used for |
|---|---|---|---|
| TRAIN | 80 % of official trainval, stratified | {S0['counts']['train']} | fitting (scaler, vocabulary, mRMR, K-NN reference set) |
| VAL | 20 % of official trainval, stratified | {S0['counts']['val']} | every decision (preprocessing, parameters, K, distance, k) |
| TEST | official test list | {S0['counts']['test']} | one final evaluation per chosen setting |

Table: Data splits

![Images per breed in TRAIN, VAL and TEST]({FIG}/dataset_breed_distribution.png)

The split is balanced: every breed has {dist.train.min()} to {dist.train.max()} TRAIN, {dist.val.min()} to {dist.val.max()} VAL and
{dist.test.min()} to {dist.test.max()} TEST images, so accuracy and macro-F1 are close to each other throughout this report and no class weighting is needed.

## 2 Methods
### 2.1 Preprocessing (from scratch)
Mean ({PC['MEAN_KERNEL_SIZE']}×{PC['MEAN_KERNEL_SIZE']}), Gaussian ({PC['GAUSSIAN_KERNEL_SIZE']}×{PC['GAUSSIAN_KERNEL_SIZE']}, σ = {PC['GAUSSIAN_SIGMA']})
and median ({PC['MEDIAN_KERNEL_SIZE']}×{PC['MEDIAN_KERNEL_SIZE']}) filters use our own sliding-window convolution and median with reflect padding [12].
Histogram equalisation (CDF mapping) and contrast stretching (2nd to 98th percentile, linear) use our own 256-bin histogram and act on the
V channel of HSV, so that hue is preserved. Per-image normalisation z-scores each channel and maps it to mean {PC['NORM_TARGET_MEAN']} and
standard deviation {PC['NORM_TARGET_STD']}. Resizing uses `cv2.resize` (INTER_AREA). The order is fixed: resize, filter, contrast, normalisation.
Each step was tested alone against the baseline (Section 5.1); the **selected configuration is {sel['description']}** without any filter.

### 2.2 Method 1: handcrafted descriptors (from scratch)
| Family | Settings (selected) | How chosen | Dim |
|---|---|---|---|
| Colour | mean, std, skewness, excess kurtosis of R, G, B, H, S, V; {FC['RGB_HIST_BINS']}-bin R, G, B histograms; {FC['HUE_HIST_BINS']}-bin hue histogram | bins on VAL (8/16/32, 12/18/36) | {T12['color']['feature_count']} |
| Uniform LBP [3] | P = {FC['LBP_NEIGHBORS']}, R = {FC['LBP_RADIUS']} (bilinear), 59 bins; full image + {FC['LBP_GRID_ROWS']}×{FC['LBP_GRID_COLS']} grid | (P, R) and grid on VAL | {T12['lbp']['feature_count']} |
| GLCM [4] | {FC['GLCM_GRAY_LEVELS']} levels, d = {FC['GLCM_DISTANCES']}, θ = 0/45/90/135°, symmetric; contrast, homogeneity, energy (ASM), correlation, entropy | levels and distances on VAL; angles default | {T12['glcm']['feature_count']} |
| HOG [5] | [-1, 0, 1] gradients, unsigned, {FC['HOG_ORIENTATION_BINS']} bins with linear vote, {FC['HOG_CELL_SIZE']}-px cells, {FC['HOG_BLOCK_SIZE']}×{FC['HOG_BLOCK_SIZE']} blocks with stride 1 cell, L2-Hys | cell and bins on VAL; block default | {T12['hog']['feature_count']} |
| Pooled HOG | block-averaged HOG, {FC['HOG_POOLING_METHOD']}-pooled over a {FC['HOG_POOLING_GRID']}×{FC['HOG_POOLING_GRID']} grid, L2 | grid on VAL | {T12['pooled_hog']['feature_count']} |

Table: Handcrafted descriptors and their selected settings

Each descriptor is one function. The parameters were tuned with a coordinate search: one parameter at a time, each family scored alone
with 1-NN on VAL, ties broken towards fewer features (full table in `results/tables/stage2_descriptor_tuning.csv`).

![Descriptor parameter search on VAL (dark bar = selected value)]({FIG}/stage2_descriptor_tuning.png)

Most parameters move VAL accuracy by only one or two points (for example the {LBL[small.index[0][0]]} {PARAM.get(small.index[0][1], small.index[0][1])}: {_p(small.iloc[0])} between the best and the
worst value). The largest effect is the {LBL[big[0]]} {PARAM.get(big[1], big[1])}: the worst value ({big_lo.value}) gives {_p(big_lo.val_accuracy_1nn)} against
{_p(rng.loc[big, 'max'])} for the best. When values tie, the smaller descriptor was kept, which is why LBP uses a 2×2 grid ({T12['lbp']['feature_count']}
features) instead of the 4×4 grid with more than three times as many features.

### 2.3 Method 2: frozen Swin-Tiny backbone
`timm` [10] `swin_tiny_patch4_window7_224` [2] with Microsoft's official ImageNet-1k [11] weights (`swin_tiny_patch4_window7_224.pth`,
GitHub release v1.0.0; the same weights as timm's `.ms_in1k`). Images are resized to 224×224 and normalised with the ImageNet mean and std.
The classification head is removed and the final LayerNorm output is averaged over the 7×7 positions, which gives a **768-D** vector per image.
The network is frozen (eval mode, no gradients) and the features are cached once in `features/transformer/`. Swin-T was chosen over DeiT-S and
ViT-B/16 for its higher published ImageNet-1k accuracy at a similar (DeiT-S) or about 4× lower (ViT-B/16) cost on a CPU; this is a reasoned
choice, not a VAL experiment.

### 2.4 Method 3: bag of visual words
OpenCV SIFT [6] is run on 224×224 greyscale images (all keypoints; mean {BM['mean_keypoints_per_image']:.0f}, minimum {BM['min_keypoints']} per image).
The vocabulary is fitted with k-means (scikit-learn, seed 42, n_init 1, at most 100 iterations) on at most 200 random descriptors per **TRAIN**
image ({BM['vocab_sample_shape'][0]:,} descriptors). Every descriptor is assigned to its nearest word with our own Euclidean code, and the
histograms are L1-normalised [7]. **V = {D['bovw_cfg']['VOCABULARY_SIZE']}** was chosen on VAL from {{100, 200, 500}} (Section 5.4).

### 2.5 Feature matrices and dictionary
For each split and each of colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, transformer, BoVW and ALL (handcrafted, transformer and BoVW
concatenated, {T12['all']['feature_count']} columns) there is a float32 matrix `features/<group>/<name>_<split>_X.npy` whose rows are the images in split order.
Concatenation checks that the image ids agree, and every matrix is validated for shape, id alignment, labels and NaN/Inf values.
Every column is documented in `features/feature_dictionary.json`:

| Field | Meaning |
|---|---|
""" + "".join(f"| `{k}` | {str(v).replace('|', '/')} |\n" for k, v in D["dict_schema"].items()) + f"""
Table: Schema of one column entry in feature_dictionary.json

Besides the column list, the file holds `matrices` (for each matrix: file pattern, column count and its column range in X_ALL) and
`order_of_all`. A validator checks the dictionary against every matrix file.

### 2.6 Feature selection: mRMR
`{D['mrmr']['package']['package']}` {D['mrmr']['package']['version']} (`mrmr_classif`) [8]. Relevance is the ANOVA F-statistic, redundancy is the
absolute Pearson correlation, and they are combined as a **ratio** (relevance divided by the mean redundancy with the already selected features).
The selector is greedy and fitted on the raw TRAIN values of ALL; the selected indices are applied unchanged to VAL and TEST, and the original
values are passed to the classifier. k ∈ {{20, 50, 100}} was chosen on VAL.

### 2.7 Classifiers: 1-NN and K-NN (from scratch)
Features are standardised with the TRAIN mean and std (a std of 0 is replaced by 1). Distances are computed per batch of queries with matrix
products (Euclidean √(‖q‖² + ‖t‖² − 2 q·t); cosine 1 − q̂·t̂), without a loop over pairs. 1-NN uses the Euclidean distance [9]. K-NN uses a uniform
majority vote; ties are broken by taking, among the tied classes, the class of the nearest neighbour. The grid on VAL is
K ∈ {{3, 5, 9, 15}} × {{Euclidean, cosine}}, with ties broken towards the smaller K and then Euclidean. The chosen setting is evaluated once on TEST.
Accuracy, macro-F1 and the confusion matrices are our own code.

## 3 Network Architecture: Frozen Backbone
![Block diagram of the frozen Swin-Tiny feature extractor]({FIG}/transformer_architecture.png)

The image passes through a patch embedding and four Swin stages that halve the spatial size and double the channels, so the 224×224 input
becomes a 7×7×768 map. Global average pooling turns this map into one 768-D vector per image, which is used directly as the feature vector.

| Block | Output (one image) | Status |
|---|---|---|
""" + "".join(f"| {n} | {'×'.join(str(v) for v in s[1:])} | pretrained, frozen |\n" for n, s in TM["shapes"]) + f"""
Table: Layers of the backbone with output sizes

Input 3×224×224; {TM['n_parameters']:,} parameters, all pretrained and frozen. No new layers or head were attached (the 1000-class ImageNet head
was removed); the output is the pooled 768-D vector used as features.

## 4 Protocol
| Item | Value |
|---|---|
| Fitted on TRAIN only | standardisation statistics, k-means vocabulary, mRMR selector, K-NN reference set |
| Decided on VAL only | preprocessing configuration, descriptor parameters, vocabulary size, K and distance per feature set, mRMR k |
| TEST | evaluated once per final setting, after all decisions were frozen |
| Seeds | split {D['dataset_cfg']['RANDOM_SEED']}, SIFT subsample 42, k-means 42 (`config/*.json`) |
| Hardware | {hw} |
| Software | Python {hwd['python']}, NumPy {hwd['numpy']}, PyTorch {hwd.get('torch')} |
| Time budget | about 25 minutes of compute for all stages on the hardware above |
| Logging | every stage appends to `docs/experiment_log.md` |

Table: Experimental protocol

## 5 Results
### 5.1 Table 1.1: Preprocessing
""" + _tbl(D["t11"], [("experiment", "Exp"), ("configuration", "Configuration"), ("val_accuracy_1nn", "VAL acc"), ("feature_count", "Features"), ("time_per_image_ms", "ms / image")],
           {"val_accuracy_1nn": lambda v: _p(v, 2), "time_per_image_ms": lambda v: f"{v:.1f}"}) + f"""
Table: Table 1.1, one preprocessing change at a time (all handcrafted features, 1-NN, VAL)

Every filter, contrast change and normalisation **lowered** VAL accuracy compared with the 128×128 baseline B0. Smoothing removes the fur
micro-texture that LBP and GLCM measure (LBP alone {_p(T11['B0']['val_acc_lbp'])} → {_p(T11['F2']['val_acc_lbp'])} with the Gaussian), and
equalisation and normalisation distort the colour statistics (colour alone {_p(T11['B0']['val_acc_color'])} → {_p(T11['N1']['val_acc_color'])} with
per-image normalisation). Only 64×64 beat the baseline, by one image out of {S0['counts']['val']}, which is well inside the ±{se:.1f}-point standard error,
so the honest reading is that 64×64 is not worse. It is also {T11['B0']['time_per_image_ms'] / T11['R2']['time_per_image_ms']:.1f}× faster and
{100 * (1 - T11['R2']['feature_count'] / T11['B0']['feature_count']):.0f} % smaller, so following the rule fixed before the experiment,
**{sel['description']}** was selected.

![1-NN VAL accuracy for each preprocessing change]({FIG}/fig2_preprocessing_val_accuracy.png)

The bar chart shows the same experiments: all bars except R2 (64×64) are below the baseline, and the filters F1 and F2 cost the most
({_p(T11['B0']['val_accuracy_1nn'] - T11['F1']['val_accuracy_1nn'])} and {_p(T11['B0']['val_accuracy_1nn'] - T11['F2']['val_accuracy_1nn'])}). The image size has
almost no effect on accuracy, but a large one on the feature count and the extraction time.

### 5.2 Preprocessing examples and histograms
![Every preprocessing operation on three example images]({FIG}/prep_overview.png)

The overview applies each operation to the same three images. The filters blur fur and edges, histogram equalisation and stretching raise the
contrast, and per-image normalisation shifts the overall brightness and colour. These are exactly the cues (fine texture and absolute colour)
that the handcrafted descriptors rely on, which explains the drops in Table 1.1.

![Resizing to 128×128, 96×96 and 64×64 with V-channel histograms]({FIG}/prep_resize.png)

INTER_AREA resizing averages blocks of pixels, so the intensity histogram keeps the same overall shape at all three sizes while the finest
detail disappears at 64×64. Since the distribution of intensities barely changes, the colour features stay the same and accuracy is almost
unchanged (R1, R2 in Table 1.1), while the HOG and LBP grids become smaller.

![Mean filter 3×3: image and V-channel histogram before and after]({FIG}/prep_mean.png)

The 3×3 mean filter replaces every pixel by the average of its neighbourhood. The histogram keeps roughly the same range,
because a small window changes the global intensity distribution very little, but the image loses its fine detail. The loss of local contrast lowered VAL accuracy to
{_p(T11['F1']['val_accuracy_1nn'])} (F1).

![Gaussian filter 5×5, σ = 1: image and V-channel histogram before and after]({FIG}/prep_gaussian.png)

The Gaussian filter weights nearby pixels more than distant ones, but with a 5×5 window it smooths more than the 3×3 mean filter. It gives
the lowest accuracy of all experiments ({_p(T11['F2']['val_accuracy_1nn'])}, F2), because it removes most of the micro-texture used by LBP and GLCM.

![Median filter 3×3: image and V-channel histogram before and after]({FIG}/prep_median.png)

The median filter removes isolated outliers but keeps edges sharper than linear smoothing, and its histogram stays close to the original.
It is the least harmful filter ({_p(T11['F3']['val_accuracy_1nn'])}, F3), but it still removes fine texture and does not help.

![Histogram equalisation of the V channel: image and histogram before and after]({FIG}/prep_hist_eq.png)

Equalisation maps every V value through the cumulative histogram, so the output histogram is spread over the full 0 to 255 range. Dark and
bright images become similar, but noise in flat backgrounds is amplified and the brightness differences between breeds are removed,
giving {_p(T11['C1']['val_accuracy_1nn'])} (C1).

![Contrast stretching (2nd to 98th percentile) of the V channel]({FIG}/prep_stretch.png)

Contrast stretching maps the 2nd and 98th percentiles linearly to 0 and 255. Unlike equalisation it keeps the order and
relative spacing of the intensities and only widens the histogram (the brightest 2 % are clipped at 255), so it changes the image less and costs less accuracy ({_p(T11['C2']['val_accuracy_1nn'])}, C2).

![Per-image intensity normalisation (mean {PC['NORM_TARGET_MEAN']}, std {PC['NORM_TARGET_STD']} per channel)]({FIG}/prep_per_image.png)

Per-image normalisation moves every image to the same mean and spread, so the histogram is centred at {PC['NORM_TARGET_MEAN']}. This removes the absolute
brightness and colour of the coat, which is a useful cue for breeds; the colour features suffer most
(colour alone {_p(T11['B0']['val_acc_color'])} → {_p(T11['N1']['val_acc_color'])}).

### 5.3 Handcrafted feature visualisations
![Colour histograms of four breeds (Bengal, Ragdoll, chihuahua, boxer)]({FIG}/fig3_color_histograms.png)

The hue histograms separate the breeds visibly, for example the orange-brown boxer and the grey-white Ragdoll. However, the background often
covers a large part of the image and contributes as much to the histogram as the pet, so images of the same breed with different backgrounds
can be further apart than images of different breeds.

![Uniform LBP code maps and histograms of the same four breeds]({FIG}/fig3_lbp_histograms.png)

The LBP code maps show the fur texture as fine patterns, and the histograms are dominated by the same few uniform patterns (flat areas and
straight edges) for all four breeds. They differ mainly in the proportions of these bins, which explains why LBP alone reaches only
{pc(T12['lbp']['knn_test_acc'])} TEST accuracy.

![GLCM matrices and GLCM statistics of the four breeds]({FIG}/fig3_glcm_statistics.png)

The GLCM of a smooth short coat is concentrated near its diagonal (high homogeneity, low contrast), while long or patterned fur spreads it
out. These differences are real, but within-breed variation from the background and the lighting is of the same size, so GLCM alone gives
{pc(T12['glcm']['knn_test_acc'])} on TEST.

![Example images with HOG cells, LBP code map and SIFT keypoints]({FIG}/fig7_descriptor_visualisations.png)

HOG captures the outline of the pet and of strong background edges equally, LBP responds to texture everywhere in the image, and SIFT puts
many keypoints on textured background as well as on the face. None of the handcrafted descriptors knows where the pet is, which is the main
reason for their low accuracy compared with the transformer.

![HOG computation steps: grey image, horizontal and vertical gradients, magnitude and orientation]({FIG}/fig7_hog_gradient_steps.png)

The steps show how HOG is built from scratch: the [-1, 0, 1] gradients give the edge magnitude and orientation. Strong gradients lie on the outline of the
pet and on background edges, while the fur gives many weak responses. Each 8×8 cell then collects an orientation histogram weighted by the
magnitude. Block normalisation (L2-Hys) then makes the descriptor robust to lighting changes.

### 5.4 BoVW vocabulary size
""" + _tbl(tb, [("vocabulary_size", "V"), ("val_accuracy_1nn", "VAL 1-NN"), ("kmeans_fit_s", "k-means fit (s)"), ("matrix_mb_all_splits", "Matrix (MB)")],
           {"val_accuracy_1nn": lambda v: _p(v, 2), "kmeans_fit_s": lambda v: f"{v:.1f}", "matrix_mb_all_splits": lambda v: f"{v:.2f}"}) + f"""
Table: BoVW vocabulary size on VAL

Larger vocabularies give sparser histograms (about {BM['mean_keypoints_per_image']:.0f} keypoints spread over up to 500 words), so the distances become
noisier. V = 100 is both the most accurate and the cheapest setting.

![BoVW: VAL accuracy and k-means fit time against the vocabulary size]({FIG}/stage4_bovw_vocabulary.png)

Accuracy falls slightly as V grows while the k-means fit time grows roughly linearly with V ({tb[0]['kmeans_fit_s']:.0f} s to {tb[-1]['kmeans_fit_s']:.0f} s),
so a larger vocabulary has no benefit here.

### 5.5 Table 1.2: Feature sets
""" + _tbl([{**r, "set": LBL[r["feature_set"]], "setting": f"K={r['knn_K']}, {r['knn_distance']}"} for r in D["t12"]],
           [("set", "Feature set"), ("feature_count", "Features"), ("nn1_val_acc", "1-NN VAL"), ("nn1_test_acc", "1-NN TEST"), ("setting", "K-NN"),
            ("knn_val_acc", "K-NN VAL"), ("knn_val_f1", "VAL F1"), ("knn_test_acc", "K-NN TEST"), ("knn_test_f1", "TEST F1")],
           {k: pc for k in ("nn1_val_acc", "nn1_test_acc", "knn_val_acc", "knn_val_f1", "knn_test_acc", "knn_test_f1")}) + f"""
Table: Table 1.2, accuracy and macro-F1 of every feature set

The transformer dominates ({pc(T12['transformer']['knn_test_acc'])} TEST); the best single handcrafted family is HOG ({pc(T12['hog']['knn_test_acc'])}).
ALL is worse than the transformer alone because K-NN weighs all {T12['all']['feature_count']} standardised columns equally and
{T12['all']['feature_count'] - 768} of them are weak. The tuned K-NN improves on 1-NN for
{sum(T12[s]['knn_test_acc'] > T12[s]['nn1_test_acc'] for s in LBL)} of 9 feature sets, most for ALL
({pc(T12['all']['nn1_test_acc'])} → {pc(T12['all']['knn_test_acc'])}).

![Confusion matrix, Swin-T backbone, K-NN on TEST]({FIG}/fig6_confusion_transformer_test.png)

The matrix has a strong diagonal ({_p(cm['transformer'][0])}). The largest confusions (true → predicted, count) are {cm['transformer'][3]}.
They are visually similar breeds, and {_p(cm['transformer'][1], 0)} of all errors stay within the same species (cat or dog), against
{_p(cm['transformer'][2], 0)} if errors were random.

![Confusion matrix, all handcrafted features, K-NN on TEST]({FIG}/fig6_confusion_handcrafted_test.png)

The handcrafted matrix is spread almost uniformly off the diagonal ({_p(cm['handcrafted'][0])} correct). {_p(cm['handcrafted'][1], 0)} of the errors
stay within the species, against {_p(cm['handcrafted'][2], 0)} by chance, so the features carry some cat-versus-dog information but very little about
the breed: the errors are not concentrated on similar breeds as for the transformer.

![Confusion matrix, BoVW, K-NN on TEST]({FIG}/fig6_confusion_bovw_test.png)

BoVW behaves like the handcrafted features ({_p(cm['bovw'][0])} correct, {_p(cm['bovw'][1], 0)} of the errors within the species against
{_p(cm['bovw'][2], 0)} by chance), with no clear structure in the errors. Local SIFT patterns from the background and the pet are mixed in one histogram, so the classifier mostly guesses.

![Confusion matrix, ALL, K-NN on TEST]({FIG}/fig6_confusion_all_test.png)

ALL keeps the diagonal of the transformer but with more scattered errors ({_p(cm['all'][0])} correct; largest confusions {cm['all'][3]}). The extra
handcrafted and BoVW columns add noise to every distance and move some neighbours to the wrong breed.


![Confusion matrices of the remaining feature sets (colour, LBP, GLCM, HOG, pooled HOG), K-NN on TEST]({FIG}/fig6_confusion_other_test.png)

""" + _others(D) + f"""
### 5.6 Table 1.3: K-NN grid
| Feature set | E3 | E5 | E9 | E15 | C3 | C5 | C9 | C15 | Chosen | TEST acc |
|---|---|---|---|---|---|---|---|---|---|---|
""" + "".join(t13_row(s) for s in LBL) + f"""
Table: Table 1.3, VAL accuracy (%) for every K and distance (E = Euclidean, C = cosine; bold = chosen) and TEST accuracy of the chosen setting

Cosine wins for {sum(r['knn_distance'] == 'cosine' for r in D['t12'])} of 9 feature sets. After standardisation, images with strong edges or many keypoints have
longer vectors; cosine compares only the direction of the vector, which suits HOG (edge strength varies with lighting), BoVW (sparse
histograms) and the transformer embedding. LBP and GLCM are low-dimensional and their absolute values are meaningful, so the Euclidean
distance is as good or better there. Strong features prefer a small K (transformer K = {T12['transformer']['knn_K']}), weak and noisy ones a larger K
(HOG, BoVW and all handcrafted, K = 15). TEST was evaluated only for the chosen setting.

![VAL accuracy versus K for every feature set (circle = chosen setting)]({FIG}/fig4_val_accuracy_vs_k.png)

For the transformer both curves stay within about two points, so the choice of K hardly matters, and cosine is above
Euclidean for every K. For HOG, BoVW and all handcrafted features the cosine accuracy is highest at K = 15, because averaging more
neighbours reduces the effect of single wrong neighbours; for LBP and GLCM accuracy falls with K, because their nearest neighbour is
already the most informative one.

### 5.7 Why VAL over-estimates handcrafted features
""" + "".join([
        "| Feature set | 1-NN VAL | 1-NN TEST | Drop (points) |\n|---|---|---|---|\n",
        "".join(f"| {LBL[s]} | {pc(gap[s]['val_1nn_acc'])} | {pc(gap[s]['test_1nn_acc'])} | {100 * (gap[s]['val_1nn_acc'] - gap[s]['test_1nn_acc']):.1f} |\n" for s in LBL if s in gap)]) + f"""
Table: 1-NN accuracy on VAL and TEST

The official lists are blocks of consecutive image numbers (for example Abyssinian 1 to 9 in test, 10 to 19 in trainval), and consecutive
numbers often come from the same photo session. Our VAL is a random part of trainval, so many VAL images have a "sibling" (number ±3) in TRAIN,
while TEST images do not. Among the VAL images correctly classified by colour 1-NN, {_p(gap['color']['sibling_share_of_correct'], 0)} had a sibling as
nearest neighbour, against {_p(gap['color']['chance_sibling_share'], 0)} expected by chance. This explains drops such as colour
{pc(gap['color']['val_1nn_acc'])} → {pc(gap['color']['test_1nn_acc'])}, while the transformer is stable ({pc(gap['transformer']['val_1nn_acc'])} →
{pc(gap['transformer']['test_1nn_acc'])}). TEST was still never used for a decision.

### 5.8 Table 1.4: Feature selection with mRMR
""" + _tbl(D["t14"], [("k", "k"), ("knn_setting", "K-NN"), ("val_acc", "VAL acc"), ("test_acc", "TEST acc"), ("test_f1", "TEST F1"), ("selection_time_s", "Selection (s)"),
                      ("n_handcrafted", "#Handcrafted"), ("n_transformer", "#Transformer"), ("n_bovw", "#BoVW"), ("chosen_on_val", "Chosen")],
           {"val_acc": lambda v: _p(v, 2), "test_acc": lambda v: _p(v, 2), "test_f1": lambda v: _p(v, 2), "selection_time_s": lambda v: f"{v:.1f}", "chosen_on_val": lambda v: "✓" if v else ""}) + f"""
Table: Table 1.4, mRMR on ALL with the K-NN setting of ALL from Table 1.3

mRMR selects only transformer columns, because their F-statistics are far higher than those of any handcrafted or BoVW column. Keeping
{k14['k']} of {T12['all']['feature_count']} columns raises TEST accuracy from {pc(T12['all']['knn_test_acc'])} (ALL) to {pc(k14['test_acc'])} and cuts the
prediction time from {T12['all']['knn_predict_ms_per_image']:.3f} to {k14['predict_ms_per_image']:.3f} ms per image.

![VAL accuracy versus k for mRMR and selected features per method]({FIG}/fig5_mrmr_val_accuracy.png)

Accuracy still rises at k = {k14['k']}, so the optimum may lie above the allowed grid; with only 20 columns the selected set already reaches
{_p(D['t14'][0]['val_acc'])} on VAL. The right panel confirms that no handcrafted or BoVW column is selected at any k.

### 5.9 Table 1.5: Cost
""" + _tbl(D["t15"], [("category", "Category"), ("item", "Item"), ("time_per_image_ms", "Extraction (ms/img)"), ("memory_mb", "Memory (MB)"), ("selection_time_s", "Selection (s)"), ("predict_ms_per_image", "Predict (ms/img)")],
           {"time_per_image_ms": lambda v: f"{v:.2f}", "memory_mb": lambda v: f"{v:.2f}", "selection_time_s": lambda v: f"{v:.1f}", "predict_ms_per_image": lambda v: f"{v:.3f}"}) + f"""
Table: Table 1.5, cost of every method ({hw})

Memory is the size of the float32 feature matrices for all 7,349 images (plus the model weights or the vocabulary where relevant; see
`memory_note` in the CSV). All times are measured. Swin-T extraction ({1000 * TM['time_per_image_s']:.0f} ms per image on 4 CPU cores) is about
{TM['time_per_image_s'] / D['hc_cost']['handcrafted_total_per_image_s']:.0f}× slower than all handcrafted descriptors together, but its 768-D vectors make
prediction faster than the {T12['handcrafted']['feature_count']}-D handcrafted vectors.

![Feature extraction time per image for every method]({FIG}/cost_extraction_time.png)

On the logarithmic scale the transformer is the most expensive extractor, followed by BoVW (SIFT detection dominates its
{1000 * BM['time_per_image_s']:.0f} ms per image). Among the handcrafted descriptors colour and GLCM are the slowest, and HOG is the fastest despite
having the most features.

## 6 Discussion
**What worked.** The frozen transformer ({pc(T12['transformer']['knn_test_acc'])} on TEST without any training); the cosine distance for
high-dimensional or histogram features; mRMR to remove the weak columns from ALL; a tuned K instead of 1-NN for noisy features.

**What did not work, and why.** Every smoothing, contrast and normalisation step, because they remove the texture and colour cues the
descriptors rely on; larger BoVW vocabularies, because the histograms become sparse; and naive concatenation (ALL), because K-NN gives every
column the same weight.

**Accuracy versus cost.** Handcrafted features are cheap ({1000 * D['hc_cost']['handcrafted_total_per_image_s']:.1f} ms per image) but about {ratio:.0f}× less
accurate. The transformer costs {1000 * TM['time_per_image_s']:.0f} ms per image and {TM['weights_file_mb']:.0f} MB of weights and is the clear winner;
mRMR-{k14['k']} reaches the transformer's accuracy with only {k14['k']} columns and the fastest prediction.

**Limitations.** VAL is optimistic for low-level features (Section 5.7); {S0['counts']['val']} VAL images give a standard error of about
±{se:.1f} points, so small differences between settings are not significant; the descriptor tuning was a coordinate search, not a full grid; the
backbone choice is based on published numbers, not on VAL; and the times were measured on a 4-core cloud CPU, not on the team's laptops.

## 7 Individual Contributions
<div class="contrib" markdown="1">

| Member | ID | Contribution |
|---|---|---|
""" + "".join(f"| {n} | {i} | {_contrib_cell(c)} |\n" for (n, i), c in zip(TEAM, CONTRIB)) + """
</div>

Table: Individual contributions

## References
1. O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, "Cats and dogs," in *Proc. IEEE CVPR*, 2012, pp. 3498–3505.
2. Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin and B. Guo, "Swin Transformer: Hierarchical vision transformer using shifted windows," in *Proc. IEEE/CVF ICCV*, 2021, pp. 10012–10022.
3. T. Ojala, M. Pietikäinen and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 24, no. 7, pp. 971–987, 2002.
4. R. M. Haralick, K. Shanmugam and I. Dinstein, "Textural features for image classification," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-3, no. 6, pp. 610–621, 1973.
5. N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE CVPR*, 2005, pp. 886–893.
6. D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *Int. J. Comput. Vis.*, vol. 60, no. 2, pp. 91–110, 2004.
7. G. Csurka, C. R. Dance, L. Fan, J. Willamowski and C. Bray, "Visual categorization with bags of keypoints," in *ECCV Workshop on Statistical Learning in Computer Vision*, 2004.
8. H. Peng, F. Long and C. Ding, "Feature selection based on mutual information: Criteria of max-dependency, max-relevance, and min-redundancy," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 27, no. 8, pp. 1226–1238, 2005.
9. T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Trans. Inf. Theory*, vol. 13, no. 1, pp. 21–27, 1967.
10. R. Wightman, "PyTorch Image Models (timm)," GitHub repository, 2019. https://github.com/huggingface/pytorch-image-models
11. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE CVPR*, 2009, pp. 248–255.
12. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.

## Appendix A: Repository and Reproduction
| Folder | Contents |
|---|---|
| `config/` | all parameters as JSON; values chosen on VAL are written here automatically |
| `data/` | `dataset_index.csv`, `breeds.json` and the fixed `splits/` (raw images are not tracked) |
| `src/` | code grouped by pipeline part: `data/`, `preprocessing/`, `features/`, `selection/`, `classification/`, `stages/` (one `stageN_*.py` per stage), `analysis/`, `reporting/` |
| `tests/` | pytest tests for the from-scratch algorithms and the feature matrices |
| `features/` | feature matrices per method and split, labels, image ids, vocabularies, mRMR outputs, scalers, `feature_dictionary.json` |
| `results/` | `tables/` (CSV), `figures/`, `predictions/`, `metrics/`, `cost_analysis/` |
| `notebooks/` | one notebook per stage plus `demo_reproduce_table_1_3.ipynb` |
| `report/` | this report (PDF, HTML and markdown source) |

Table: Repository structure

| Command | What it does |
|---|---|
| `pip install -r requirements.txt` | install the dependencies |
| `python -m src.data.download_data` | download the dataset (about 800 MB, once) |
| `python -m pytest -q tests` | run the unit tests |
| `python -m src.main` | run all stages (about 30 to 60 minutes on a laptop CPU) |
| `python -m src.main --only 13 14` | regenerate the figures, the dashboard and this report |
| `python -m src.reporting.report` | rebuild only this report from the saved results |

Table: Commands to reproduce the results

The demonstration notebook `notebooks/demo_reproduce_table_1_3.ipynb` reproduces Table 1.3 from the cached feature matrices in a few minutes.
"""
    return md


# ------------------------------------------------------------------ HTML
CSS = """
@page{size:A4;margin:18mm 17mm 20mm 17mm;border:1px solid #000;padding:8mm 9mm 6mm 9mm;
  @bottom-center{content:counter(page);font-family:Inter,'Segoe UI',Arial,sans-serif;font-size:10pt;vertical-align:top;padding-top:3mm}}
@page cover{padding:8mm 9mm}
*{box-sizing:border-box}
html{-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{font-family:Inter,'Segoe UI',Arial,sans-serif;font-size:10pt;line-height:1.42;color:#111;margin:0;background:#fff}
p{margin:0 0 7px 0;text-align:justify;hyphens:auto}
h2{font-size:17pt;font-weight:700;margin:0 0 10px 0;break-before:page;break-after:avoid}
h3{font-size:12pt;font-weight:700;margin:14px 0 6px 0;break-after:avoid}
h2+h3{margin-top:4px}
ul,ol{margin:0 0 8px 0;padding-left:20px} li{margin:2px 0}
code{font-family:'JetBrains Mono','DejaVu Sans Mono',Consolas,monospace;font-size:8.6pt}
table{border-collapse:collapse;margin:8px auto 2px auto;font-size:8.3pt;line-height:1.25;break-inside:auto}
tr{break-inside:avoid}
th,td{border:0.6pt solid #000;padding:2.5px 6px;text-align:center;vertical-align:middle}
th{background:#ececec;font-weight:700}
.cap{font-style:italic;font-size:8.6pt;text-align:center;margin:3px 0 12px 0;color:#222}
figure{margin:8px 0 0 0;break-inside:avoid;text-align:center}
figure img{max-width:100%;max-height:118mm;display:block;margin:0 auto}
figure.big img{max-height:165mm}
figure.half img{max-height:84mm}
.contrib table{width:100%} .contrib td{text-align:left;white-space:normal;padding:5px 7px} .contrib td:nth-child(3){width:62%} .contrib td ul{margin:1px 0 4px;padding-left:16px} .contrib td li{margin:0} .contrib td:first-child{white-space:nowrap}
.cover{page:cover;height:100%;text-align:center;display:flex;flex-direction:column;align-items:center}
.cover img{width:62mm;margin-top:28mm}
.cover .course{font-size:18pt;margin-top:18mm}
.cover .title{font-size:16pt;margin-top:3mm;line-height:1.35}
.cover .sub{font-size:11pt;margin-top:6mm;color:#333}
.cover .names{font-size:10.5pt;font-weight:700;margin-top:9mm;line-height:1.55}
.cover .date{font-size:10.5pt;margin-top:6mm}
.toc h2{margin-bottom:10px}
.toc .row{display:flex;align-items:baseline;font-size:9.6pt;margin:2.4px 0}
.toc .row.l2{font-weight:700;font-size:10.4pt;margin-top:5px}
.toc .row.l3{padding-left:20px;font-size:8.8pt}
.toc .row .t{white-space:nowrap;overflow:hidden;max-width:92%}
.toc .row.lf .t, .toc .row.lt .t{white-space:normal;overflow:visible;max-width:93%}
.toc .row .d{flex:1;border-bottom:1px dotted #000;margin:0 3px;position:relative;top:-3px;min-width:10px}
.toc .row .n{min-width:14px;text-align:right}
.toc .row.lf,.toc .row.lt{font-size:8.6pt;margin:2px 0}
.summary h2{break-before:auto}
"""


def _render_pdf(html_path, pdf_path):
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            pg.goto(Path(html_path).resolve().as_uri(), wait_until="networkidle")
            pg.pdf(path=str(pdf_path), prefer_css_page_size=True, print_background=True)
            b.close()
    except ImportError:   # Node.js Playwright (tools/html_to_pdf.js)
        subprocess.run(["node", str(config.ROOT / "tools" / "html_to_pdf.js"), str(html_path), str(pdf_path)], check=True)


def _postprocess(body_html):
    """Number figures and tables, give headings ids; return html and the entries for the contents and the lists."""
    from bs4 import BeautifulSoup
    s = BeautifulSoup(body_html, "html.parser")
    figs, tabs, heads = [], [], []
    for img in s.find_all("img"):
        cap = img.get("alt", "")
        n = len(figs) + 1
        src = img["src"]
        cls = "big" if "confusion" in src else "half" if re.search(r"prep_(mean|gaussian|median|hist_eq|stretch|per_image|resize)", src) else ""
        fig = s.new_tag("figure", attrs={"class": cls})
        img.wrap(fig)
        p = fig.parent
        if p.name == "p":
            p.unwrap()
        c = s.new_tag("div", attrs={"class": "cap", "id": f"fig{n}"}); c.string = f"Figure {n}: {cap}"
        fig.append(c)
        figs.append((f"fig{n}", f"Figure {n}: {cap}"))
    for p in s.find_all("p"):
        t = p.get_text()
        if t.startswith("Table: "):
            n = len(tabs) + 1
            cap = t[len("Table: "):]
            p.name = "div"; p["class"] = "cap"; p["id"] = f"tab{n}"; p.string = f"Table {n}: {cap}"
            tabs.append((f"tab{n}", f"Table {n}: {cap}"))
    for td in s.find_all(["td", "th"]):
        if len(td.get_text()) <= 22:
            td["style"] = "white-space:nowrap"
    for i, h in enumerate(s.find_all(["h2", "h3"])):
        h["id"] = f"h{i}"
        heads.append((f"h{i}", h.name, h.get_text()))
    return str(s), figs, tabs, heads


def _norm(t):
    return re.sub(r"[^0-9A-Za-z]", "", t)   # the PDF text layer maps some punctuation to private code points


def _find_pages(pdf_path, keys, start):
    """First page (1-based, >= start) containing each text, searching in order."""
    from pypdf import PdfReader
    pages = [_norm(p.extract_text() or "") for p in PdfReader(str(pdf_path)).pages]
    out, cur = {}, start
    for k, txt in keys:
        needle = _norm(txt)[:60]
        for i in range(cur - 1, len(pages)):
            if needle in pages[i]:
                out[k] = i + 1; cur = i + 1
                break
    return out


def build_report(D=None):
    D = D or load_data()
    md = _markdown(D)
    (R / "milestone1_report_source.md").write_text(md["summary"] + "\n" + md["body"], encoding="utf-8")
    conv = lambda t: markdown.markdown(t, extensions=["tables", "sane_lists", "md_in_html"])
    summary, _, sum_tabs, _ = _postprocess(conv(md["summary"]))
    body, figs, tabs, heads = _postprocess(conv(md["body"]))
    # the summary table is Table 1, so renumber the body tables
    off = len(sum_tabs)
    body = re.sub(r'id="tab(\d+)">Table (\d+):', lambda m: f'id="tab{int(m.group(1)) + off}">Table {int(m.group(2)) + off}:', body)
    tabs = sum_tabs + [(f"tab{int(k[3:]) + off}", re.sub(r"^Table (\d+):", lambda m: f"Table {int(m.group(1)) + off}:", t)) for k, t in tabs]
    names = "<br>".join(f"{n} {i}" for n, i in TEAM)
    cover = f"""<section class="cover"><img src="assets/asu_logo.png" alt="">
<div class="course">CSE480 Machine Vision</div>
<div class="title">Milestone 1 Report: Pet Breed Classification with<br>Handcrafted, Transformer and Bag-of-Visual-Words Features</div>
<div class="sub">Oxford-IIIT Pet, from-scratch nearest-neighbour classifiers</div>
<div class="names"><div style="margin-bottom:2mm">{TEAM_NAME}</div>{names}</div>
<div class="date">Mechatronics Engineering Department<br>Fall 2026</div></section>"""

    def row(cls, anchor, text, pages):
        return f'<div class="row {cls}"><span class="t">{text}</span><span class="d"></span><span class="n">{pages.get(anchor, "")}</span></div>'

    def html(pages):
        toc = "".join(row("l2" if lvl == "h2" else "l3", a, t, pages) for a, lvl, t in heads)
        lof = "".join(row("lf", a, t, pages) for a, t in figs)
        lot = "".join(row("lt", a, t, pages) for a, t in tabs)
        return (f"<!doctype html><html><head><meta charset='utf-8'><title>CSE480 Milestone 1 Report</title><style>{CSS}</style></head><body>"
                f"{cover}<section class='summary'>{summary.replace('<h2', '<h2 style=\"break-before:page\"', 1)}</section>"
                f"<section class='toc'><h2>Table of Contents</h2>{toc}</section>"
                f"<section class='toc'><h2>List of Figures</h2>{lof}</section>"
                f"<section class='toc'><h2>List of Tables</h2>{lot}</section>{body}</body></html>")

    hp = R / "milestone1_report.html"; pdf = R / "milestone1_report.pdf"
    try:
        # pass 1 with placeholder numbers, then read the pages back and fill them in
        hp.write_text(html({a: "00" for a, *_ in heads + figs + tabs}), encoding="utf-8")
        _render_pdf(hp, pdf)
        from pypdf import PdfReader
        n_pages = len(PdfReader(str(pdf)).pages)
        # the body starts after the last row of the list of tables (the lists repeat every caption)
        lot = _find_pages(pdf, [("lot", "List of Tables")], 3)["lot"]
        first = _find_pages(pdf, [("end", tabs[-1][1])], lot)["end"] + 1
        pages = _find_pages(pdf, [(a, t) for a, _, t in heads], first)
        pages.update(_find_pages(pdf, figs, first))
        pages.update(_find_pages(pdf, tabs[:off], 2)); pages.update(_find_pages(pdf, tabs[off:], first))
        hp.write_text(html(pages), encoding="utf-8")
        _render_pdf(hp, pdf)
        missing = [a for a, *_ in heads + figs + tabs if a not in pages]
        print(f"report: {n_pages} pages, {len(figs)} figures, {len(tabs)} tables" + (f", page not found for {missing}" if missing else ""))
    except Exception as e:  # no Chromium available: open report/milestone1_report.html in a browser and print to PDF
        hp.write_text(html({}), encoding="utf-8")
        print("PDF not generated:", e)


if __name__ == "__main__":
    build_report()
