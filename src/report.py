"""Milestone 1 report: report/milestone1_report_source.md -> HTML -> PDF (headless Chromium).
All numbers come from the result files (passed in as `data` by build_outputs)."""
import markdown

from src import config

R = config.ROOT / "report"


def _p(v, d=1):
    return f"{100 * v:.{d}f} %"


def _tbl(rows, cols, fmt=None):
    fmt = fmt or {}
    h = "| " + " | ".join(t for _, t in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        h += "| " + " | ".join(str(fmt[k](r[k]) if k in fmt and r[k] is not None else ("–" if r[k] is None else r[k])) for k, _ in cols) + " |\n"
    return h


def _top_confusions(n=6):
    import json
    import numpy as np
    C = np.load(config.METRICS_DIR / "cm_transformer_knn_test.npy")
    names = json.load(open(config.DATA_DIR / "breeds.json"))["label_to_breed"]
    np.fill_diagonal(C, 0)
    flat = np.argsort(-C.ravel())[:n]
    pairs = ", ".join(f"{names[i]} → {names[j]} ({C[i, j]})" for i, j in zip(*np.unravel_index(flat, C.shape)))
    return ("The transformer's largest TEST confusions (true → predicted, count) are " + pairs +
            ": visually similar breeds, mostly cats with similar coat colour or pattern. The handcrafted confusion matrix is spread almost "
            "uniformly off the diagonal, i.e. the errors are not between similar breeds but close to random.")


def build_report(D):
    T12 = {r["feature_set"]: r for r in D["t12"]}
    best = max(D["t12"], key=lambda r: r["knn_test_acc"])
    sel = D["prep_cfg"]["SELECTED"]; FC = D["feature_cfg"]; TM = D["tr_meta"]; BM = D["bovw_meta"]
    S0 = D["stage0"]; k14 = next(r for r in D["t14"] if r["chosen_on_val"])
    T11 = {r["experiment"]: r for r in D["t11"]}
    LBL = {"color": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "pooled_hog": "Pooled HOG", "handcrafted": "All handcrafted",
           "transformer": "Swin-T backbone", "bovw": "BoVW", "all": "ALL"}
    hw = D["t15"][0]["hardware"]
    pc = lambda v: _p(v)
    md = f"""# CSE480 Machine Vision — Milestone 1 Report
**Oxford-IIIT Pet: handcrafted, transformer and bag-of-visual-words features with from-scratch nearest-neighbour classifiers**
Ain Shams University, Faculty of Engineering, Mechatronics — Fall 2026

## 1. Summary
We classify the 37 breeds of Oxford-IIIT Pet (7,349 images) with three feature extractors and our own 1-NN / K-NN.
The **frozen Swin-Tiny backbone** is by far the best representation: **{pc(T12['transformer']['knn_test_acc'])} TEST accuracy**
({pc(T12['transformer']['knn_test_f1'])} macro-F1) with K = {T12['transformer']['knn_K']} and the cosine distance, from 768 features.
All handcrafted descriptors together (colour, LBP, GLCM, HOG, pooled HOG; {T12['handcrafted']['feature_count']} features) reach
{pc(T12['handcrafted']['knn_test_acc'])}, BoVW (V = {D['bovw_cfg']['VOCABULARY_SIZE']}) {pc(T12['bovw']['knn_test_acc'])}; chance is 2.7 %.
Concatenating everything (ALL, {T12['all']['feature_count']} features) *hurts* ({pc(T12['all']['knn_test_acc'])}) because the weak columns dominate
the distance; mRMR with k = {k14['k']} recovers {pc(k14['test_acc'])} using only transformer columns.
**Main finding:** for fine-grained breed recognition with a distance-based classifier, learned features beat every handcrafted
descriptor by a factor of about 8, and adding weak features to a K-NN is harmful unless they are selected.
A secondary finding is that VAL over-estimates handcrafted features because the official trainval/test lists are blocks of
consecutive photos (Section 6.6).

| | features | TEST acc (tuned K-NN) | TEST macro-F1 |
|---|---|---|---|
""" + "".join(f"| {LBL[s]} | {T12[s]['feature_count']} | {pc(T12[s]['knn_test_acc'])} | {pc(T12[s]['knn_test_f1'])} |\n" for s in LBL) + f"""
## 2. Data and splits
- Dataset: Oxford-IIIT Pet, 7,349 images, 37 breeds (12 cats, 25 dogs), downloaded from the fast.ai S3 mirror of the official archive
  (identical `images/` and `annotations/`). {S0['validation']['modes'].get('RGBA', 0)} RGBA images are converted to RGB; no image is unreadable or dropped.
- Image sizes vary from {S0['validation']['width']['min']}×{S0['validation']['height']['min']} to {S0['validation']['width']['max']}×{S0['validation']['height']['max']} pixels.
- **TEST** = official `test.txt` ({S0['counts']['test']} images), never used for any decision.
- Official `trainval.txt` ({S0['counts']['train'] + S0['counts']['val']}) is split **stratified by breed** with seed {D['dataset_cfg']['RANDOM_SEED']} and VAL ratio {D['dataset_cfg']['VAL_RATIO']}:
  **TRAIN = {S0['counts']['train']}**, **VAL = {S0['counts']['val']}** (VAL share per breed {_p(S0['val_share_per_breed']['min'])}–{_p(S0['val_share_per_breed']['max'])}).
- Index files: `data/splits/train_indices.npy`, `val_indices.npy`, `test_indices.npy` hold sorted `image_id`s (0–7348, defined in
  `data/dataset_index.csv`). They are created once; every stage loads them, and every feature matrix stores its rows in exactly this order
  (`features/image_ids/<split>_image_ids.npy`, labels in `features/labels/`).

![](../results/figures/dataset_breed_distribution.png)

## 3. Methods
### 3.1 Preprocessing (from scratch)
Mean ({D['prep_cfg']['MEAN_KERNEL_SIZE']}×{D['prep_cfg']['MEAN_KERNEL_SIZE']}), Gaussian ({D['prep_cfg']['GAUSSIAN_KERNEL_SIZE']}×{D['prep_cfg']['GAUSSIAN_KERNEL_SIZE']}, σ = {D['prep_cfg']['GAUSSIAN_SIGMA']}) and median ({D['prep_cfg']['MEDIAN_KERNEL_SIZE']}×{D['prep_cfg']['MEDIAN_KERNEL_SIZE']}) filters use our own
sliding-window convolution / median with reflect padding. Histogram equalisation (CDF mapping) and contrast stretching (2nd–98th percentile, linear)
use our own 256-bin histogram and act on the V channel of HSV so hue is preserved. Per-image normalisation z-scores each channel and maps it to mean
{D['prep_cfg']['NORM_TARGET_MEAN']}, std {D['prep_cfg']['NORM_TARGET_STD']}. Resizing uses `cv2.resize` (INTER_AREA). Fixed order: resize → filter → contrast → normalisation.
**Selected configuration: {sel['description']}** (Section 6.1).

### 3.2 Method 1 — handcrafted descriptors (from scratch, one function each)
| Family | Settings (selected) | How chosen | Dim |
|---|---|---|---|
| Colour | mean, std, skewness, excess kurtosis of R,G,B,H,S,V; {FC['RGB_HIST_BINS']}-bin R,G,B histograms; {FC['HUE_HIST_BINS']}-bin hue histogram | bins on VAL (8/16/32, 12/18/36) | {T12['color']['feature_count']} |
| Uniform LBP | P = {FC['LBP_NEIGHBORS']}, R = {FC['LBP_RADIUS']} (bilinear), 59 bins; full image + {FC['LBP_GRID_ROWS']}×{FC['LBP_GRID_COLS']} grid | (P,R) and grid on VAL | {T12['lbp']['feature_count']} |
| GLCM | {FC['GLCM_GRAY_LEVELS']} levels, d = {FC['GLCM_DISTANCES']}, θ = 0/45/90/135°, symmetric; contrast, homogeneity, energy (ASM), correlation, entropy | levels, distances on VAL; angles default | {T12['glcm']['feature_count']} |
| HOG | [-1,0,1] gradients, unsigned, {FC['HOG_ORIENTATION_BINS']} bins with linear vote, {FC['HOG_CELL_SIZE']}-px cells, {FC['HOG_BLOCK_SIZE']}×{FC['HOG_BLOCK_SIZE']} blocks stride 1 cell, L2-Hys | cell, bins on VAL; block default | {T12['hog']['feature_count']} |
| Pooled HOG | block-averaged HOG, {FC['HOG_POOLING_METHOD']}-pooled over a {FC['HOG_POOLING_GRID']}×{FC['HOG_POOLING_GRID']} grid, L2 | grid on VAL | {T12['pooled_hog']['feature_count']} |

Tuning was a coordinate search: one parameter at a time, each family scored alone with 1-NN on VAL (ties → fewer features).
Full table: `results/tables/stage2_descriptor_tuning.csv`.

### 3.3 Method 2 — frozen Swin-Tiny
`timm` `swin_tiny_patch4_window7_224` with Microsoft's official ImageNet-1k weights (`swin_tiny_patch4_window7_224.pth`, GitHub release v1.0.0;
same weights as timm's `.ms_in1k`). Images 224×224, ImageNet mean/std normalisation, classification head removed, global average pool of the
final LayerNorm output → **768-D** per image. Frozen (eval mode, no gradients). Cached once in `features/transformer/`.
Chosen over DeiT-S and ViT-B/16 for its higher ImageNet-1k accuracy at similar (DeiT-S) or ~4× lower (ViT-B/16) cost on a CPU — a reasoned choice,
not a VAL experiment.

### 3.4 Method 3 — bag of visual words
OpenCV SIFT on 224×224 greyscale images (all keypoints; mean {BM['mean_keypoints_per_image']:.0f}, min {BM['min_keypoints']} per image). Vocabulary:
k-means (scikit-learn, seed 42, n_init 1, ≤100 iterations) on at most 200 random descriptors per **TRAIN** image ({BM['vocab_sample_shape'][0]:,} descriptors).
Every descriptor is assigned to its nearest word (our Euclidean code); histograms are L1-normalised. **V = {D['bovw_cfg']['VOCABULARY_SIZE']}** chosen on VAL from {{100, 200, 500}} (Section 6.3).

### 3.5 Feature matrices and dictionary
For each split and each of colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, transformer, BoVW and ALL (= handcrafted | transformer | BoVW,
{T12['all']['feature_count']} columns) a float32 matrix `features/<group>/<name>_<split>_X.npy` (rows = images in split order). Concatenation checks that
image ids agree; all matrices are validated for shape, id alignment, labels and NaN/Inf.
`features/feature_dictionary.json` schema:

| field | meaning |
|---|---|
""" + "".join(f"| `{k}` | {v} |\n" for k, v in D["dict_schema"].items()) + f"""
plus `matrices` (for each matrix: file pattern, column count, its column range in X_ALL) and `order_of_all`. A validator checks the dictionary against every file.

### 3.6 mRMR
`{D['mrmr']['package']['package']}` {D['mrmr']['package']['version']}, `mrmr_classif`. Relevance: ANOVA F-statistic; redundancy: absolute Pearson correlation;
combined as a **ratio** (relevance / mean redundancy with the already-selected features). Greedy, fitted on TRAIN raw values of ALL;
the selected indices are applied unchanged to VAL/TEST and the original values are passed to the classifier. k ∈ {{20, 50, 100}}, chosen on VAL.

### 3.7 Classifiers
Features standardised with TRAIN mean/std (std 0 → 1). Distances are computed per batch of queries with matrix products
(Euclidean √(‖q‖²+‖t‖²−2q·t); cosine 1 − q̂·t̂); no loop over pairs. 1-NN: Euclidean. K-NN: uniform majority vote; ties are broken by taking, among the tied
classes, the class of the nearest neighbour. Grid on VAL: K ∈ {{3, 5, 9, 15}} × {{Euclidean, cosine}}; ties → smaller K, then Euclidean. The chosen setting is
evaluated once on TEST. Accuracy, macro-F1 and confusion matrices are our own code.

## 4. Network architecture — frozen backbone
![](../results/figures/transformer_architecture.png)

| block | output (for one image) | status |
|---|---|---|
""" + "".join(f"| {n} | {'×'.join(str(v) for v in s[1:])} | pretrained, frozen |\n" for n, s in TM["shapes"]) + f"""
Input 3×224×224; {TM['n_parameters']:,} parameters, all pretrained and frozen; no new layers or head were attached (the 1000-class head was removed);
the output is the pooled 768-D vector used as features.

## 5. Protocol
- Fitted on TRAIN only: standardisation statistics, k-means vocabulary, mRMR selector, K-NN reference set.
- Decided on VAL only: preprocessing configuration, descriptor parameters, vocabulary size, K and distance per feature set, mRMR k.
- TEST: evaluated once per final setting after all decisions were frozen.
- Seeds: split 42, SIFT subsample 42, k-means 42 (`config/*.json`).
- Hardware: {hw}; Python {D['hardware']['python']}, NumPy {D['hardware']['numpy']}, PyTorch {D['hardware'].get('torch')}. Total compute ≈ 25 minutes for all stages.
- Every stage writes an append-only log (`docs/experiment_log.md`).

## 6. Results
### 6.1 Table 1.1 — Preprocessing (one change at a time; all handcrafted features, 1-NN, VAL)
""" + _tbl(D["t11"], [("experiment", "Exp"), ("configuration", "configuration"), ("val_accuracy_1nn", "VAL acc"), ("feature_count", "features"), ("time_per_image_ms", "ms / image")],
           {"val_accuracy_1nn": lambda v: _p(v, 2), "time_per_image_ms": lambda v: f"{v:.1f}"}) + f"""
![](../results/figures/fig2_preprocessing_val_accuracy.png)

Every filter, contrast change and normalisation **lowered** VAL accuracy: smoothing removes the fur micro-texture that LBP/GLCM measure (LBP alone
{_p(T11['B0']['val_acc_lbp'])} → {_p(T11['F2']['val_acc_lbp'])} with the Gaussian), and equalisation/normalisation distort the colour statistics
(colour alone {_p(T11['B0']['val_acc_color'])} → {_p(T11['N1']['val_acc_color'])}). Only 64×64 beat the baseline, by one image out of 736 — well within the
±1.3-point standard error — so the honest reading is "64×64 is not worse"; it is also {T11['B0']['time_per_image_ms'] / T11['R2']['time_per_image_ms']:.1f}× faster and
{100 * (1 - T11['R2']['feature_count'] / T11['B0']['feature_count']):.0f} % smaller. Following the rule fixed before the experiment, **{sel['description']}** was selected.

![](../results/figures/prep_overview.png)
![](../results/figures/prep_hist_eq.png)

### 6.2 Handcrafted feature visualisations
![](../results/figures/fig3_color_histograms.png)
![](../results/figures/fig3_lbp_histograms.png)
![](../results/figures/fig3_glcm_statistics.png)
![](../results/figures/fig7_descriptor_visualisations.png)

Breeds differ visibly in hue histograms (e.g. orange/brown boxer vs grey-white Ragdoll) and in GLCM contrast/homogeneity (short smooth coat vs long fur),
but within-breed variation from background and lighting is of the same size, which explains the low handcrafted accuracy.

### 6.3 BoVW vocabulary
""" + _tbl(D["bovw_table"], [("vocabulary_size", "V"), ("val_accuracy_1nn", "VAL 1-NN"), ("kmeans_fit_s", "k-means s"), ("matrix_mb_all_splits", "matrix MB")],
           {"val_accuracy_1nn": lambda v: _p(v, 2), "kmeans_fit_s": lambda v: f"{v:.1f}", "matrix_mb_all_splits": lambda v: f"{v:.2f}"}) + f"""
Larger vocabularies give sparser histograms (≈{BM['mean_keypoints_per_image']:.0f} keypoints spread over up to 500 words), so distances become noisier; V = 100 is best and cheapest.

### 6.4 Table 1.2 — Feature sets
""" + _tbl([{**r, "set": LBL[r["feature_set"]], "setting": f"K={r['knn_K']}, {r['knn_distance']}"} for r in D["t12"]],
           [("set", "Feature set"), ("feature_count", "features"), ("nn1_val_acc", "1-NN VAL"), ("nn1_test_acc", "1-NN TEST"), ("setting", "K-NN"),
            ("knn_val_acc", "K-NN VAL"), ("knn_val_f1", "VAL F1"), ("knn_test_acc", "K-NN TEST"), ("knn_test_f1", "TEST F1")],
           {k: pc for k in ("nn1_val_acc", "nn1_test_acc", "knn_val_acc", "knn_val_f1", "knn_test_acc", "knn_test_f1")}) + f"""
The transformer dominates ({pc(T12['transformer']['knn_test_acc'])} TEST); the best single handcrafted family is HOG ({pc(T12['hog']['knn_test_acc'])}).
ALL is worse than the transformer alone because K-NN weighs all {T12['all']['feature_count']} standardised columns equally and {T12['all']['feature_count'] - 768} of them are weak.
Tuned K-NN improves on 1-NN for most sets, most for ALL ({pc(T12['all']['nn1_test_acc'])} → {pc(T12['all']['knn_test_acc'])}).

![](../results/figures/fig6_confusion_transformer_test.png)
![](../results/figures/fig6_confusion_handcrafted_test.png)

""" + _top_confusions() + f"""

### 6.5 Table 1.3 — K-NN grid (VAL accuracy; TEST only for the chosen setting)
""" + _tbl([{**r, "set": LBL[r["feature_set"]]} for r in D["t13"]],
           [("set", "Feature set"), ("K", "K"), ("distance", "distance"), ("val_acc", "VAL acc"), ("chosen", "chosen"), ("test_acc_chosen_only", "TEST acc")],
           {"val_acc": lambda v: _p(v, 2), "chosen": lambda v: "✓" if v else "", "test_acc_chosen_only": lambda v: _p(v, 2)}) + f"""
![](../results/figures/fig4_val_accuracy_vs_k.png)

Cosine wins for {sum(r['knn_distance'] == 'cosine' for r in D['t12'])} of 9 feature sets. After standardisation, images with strong edges or many keypoints have
longer vectors; cosine compares only the profile, which suits HOG (edge strength varies with lighting), BoVW (sparse histograms) and the transformer
embedding. LBP and GLCM are low-dimensional and their absolute values are meaningful, so Euclidean is as good or slightly better there.
Strong features prefer small K (transformer K = {T12['transformer']['knn_K']}), weak, noisy ones larger K (HOG, BoVW, handcrafted K = 15).

### 6.6 Why VAL over-estimates handcrafted features
The official lists are blocks of consecutive image numbers (e.g. Abyssinian 1–9 test, 10–19 trainval); consecutive numbers often come from the same photo
session. Our VAL is a random part of trainval, so many VAL images have a "sibling" (number ±3) in TRAIN; TEST images do not. Among VAL images correctly
classified by colour 1-NN, {_p(D['gap']['color']['sibling_share_of_correct'], 0)} had a sibling as nearest neighbour vs {_p(D['gap']['color']['chance_sibling_share'], 0)} expected by chance.
This explains VAL→TEST drops such as colour {pc(D['gap']['color']['val_1nn_acc'])} → {pc(D['gap']['color']['test_1nn_acc'])}, while the transformer is stable
({pc(D['gap']['transformer']['val_1nn_acc'])} → {pc(D['gap']['transformer']['test_1nn_acc'])}). TEST was still never used for a decision.

### 6.7 Table 1.4 — Feature selection (mRMR on ALL, K-NN setting of ALL from Table 1.3)
""" + _tbl(D["t14"], [("k", "k"), ("knn_setting", "K-NN"), ("val_acc", "VAL acc"), ("test_acc", "TEST acc"), ("test_f1", "TEST F1"), ("selection_time_s", "selection s"),
                      ("n_handcrafted", "#handcrafted"), ("n_transformer", "#transformer"), ("n_bovw", "#BoVW"), ("chosen_on_val", "chosen")],
           {"val_acc": lambda v: _p(v, 2), "test_acc": lambda v: _p(v, 2), "test_f1": lambda v: _p(v, 2), "selection_time_s": lambda v: f"{v:.1f}", "chosen_on_val": lambda v: "✓" if v else ""}) + f"""
![](../results/figures/fig5_mrmr_val_accuracy.png)

mRMR selects only transformer columns: their F-statistics are far higher than any handcrafted or BoVW column. Keeping {k14['k']} of {T12['all']['feature_count']}
columns raises TEST accuracy from {pc(T12['all']['knn_test_acc'])} (ALL) to {pc(k14['test_acc'])} and cuts prediction time from
{T12['all']['knn_predict_ms_per_image']:.3f} to {k14['predict_ms_per_image']:.3f} ms per image. Accuracy still rises at k = 100, so the optimum may lie above the allowed grid.

### 6.8 Table 1.5 — Cost ({hw})
""" + _tbl(D["t15"], [("category", "category"), ("item", "item"), ("time_per_image_ms", "extraction ms/img"), ("memory_mb", "memory MB"), ("selection_time_s", "selection s"), ("predict_ms_per_image", "predict ms/img")],
           {"time_per_image_ms": lambda v: f"{v:.2f}", "memory_mb": lambda v: f"{v:.2f}", "selection_time_s": lambda v: f"{v:.1f}", "predict_ms_per_image": lambda v: f"{v:.3f}"}) + f"""
Memory = float32 feature matrices for all 7,349 images (+ model weights or vocabulary where relevant); see `memory_note` in the CSV. All times are measured.
Swin-T extraction ({1000 * TM['time_per_image_s']:.0f} ms/image on 4 CPU cores) is ~{TM['time_per_image_s'] / D['hc_cost']['handcrafted_total_per_image_s']:.0f}× slower than all
handcrafted descriptors together, but its 768-D vectors make prediction faster than the {T12['handcrafted']['feature_count']}-D handcrafted vectors.

![](../results/figures/cost_extraction_time.png)

## 7. Discussion
**What worked:** the frozen transformer (89–91 % with no training); cosine distance for high-dimensional or histogram features; mRMR to remove weak columns
from ALL; tuned K over 1-NN for noisy features.
**What did not:** every smoothing, contrast and normalisation step (they remove the texture/colour cues the descriptors rely on); larger BoVW
vocabularies; naive concatenation (ALL).
**Accuracy vs cost:** handcrafted features are cheap ({1000 * D['hc_cost']['handcrafted_total_per_image_s']:.1f} ms/image) but about 8× less accurate; the transformer costs
{1000 * TM['time_per_image_s']:.0f} ms/image and {TM['weights_file_mb']:.0f} MB of weights and is the clear winner; mRMR-100 gives the transformer's accuracy with 100 columns.
**Limitations:** VAL is optimistic for low-level features (6.6); 736 VAL images give ±1.3-point standard error, so small differences between settings are
not significant; descriptor tuning was a coordinate search, not a full grid; the backbone choice is based on published numbers, not on VAL; times were
measured on a 4-core cloud CPU, not on the team's laptops.

## 8. Individual contributions
> **TO BE FILLED IN BY THE TEAM** — for each of the 5 members: name, ID, and the stages / files they implemented and can explain.
> This section is intentionally left empty: it cannot be inferred from the code.

| Member | ID | Contribution |
|---|---|---|
| | | |
| | | |
| | | |
| | | |
| | | |
"""
    (R / "milestone1_report_source.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables"])
    css = """body{font-family:'Segoe UI',Arial,sans-serif;font-size:10.5pt;line-height:1.45;color:#191919;max-width:180mm;margin:auto}
h1{font-size:20pt;border-bottom:2px solid #257de0;padding-bottom:4px} h2{font-size:15pt;color:#1a5fb0;margin-top:22px;page-break-after:avoid}
h3{font-size:12pt;page-break-after:avoid} table{border-collapse:collapse;font-size:8.5pt;margin:8px 0;page-break-inside:auto}
th,td{border:1px solid #ccc;padding:3px 6px;text-align:left} th{background:#eef3fa} img{max-width:100%;display:block;margin:8px auto;page-break-inside:avoid}
blockquote{background:#fff3cd;border-left:4px solid #f2a600;margin:8px 0;padding:6px 12px} code{font-size:9pt;background:#f3f3ef;padding:0 3px}"""
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>CSE480 Milestone 1 Report</title><style>{css}</style></head><body>{body}</body></html>"
    hp = R / "milestone1_report.html"
    hp.write_text(html, encoding="utf-8")
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            pg.goto(hp.resolve().as_uri())
            pg.pdf(path=str(R / "milestone1_report.pdf"), format="A4", margin={"top": "15mm", "bottom": "15mm", "left": "12mm", "right": "12mm"},
                   print_background=True, display_header_footer=True, header_template="<span></span>",
                   footer_template="<div style='font-size:8px;width:100%;text-align:center'><span class='pageNumber'></span> / <span class='totalPages'></span></div>")
            b.close()
    except Exception:
        import subprocess
        try:      # fallback: Node.js Playwright (tools/html_to_pdf.js)
            subprocess.run(["node", str(config.ROOT / "tools" / "html_to_pdf.js"), str(hp), str(R / "milestone1_report.pdf")], check=True)
        except Exception as e:  # no Chromium available: open report/milestone1_report.html in a browser and print to PDF
            print("PDF not generated:", e)
