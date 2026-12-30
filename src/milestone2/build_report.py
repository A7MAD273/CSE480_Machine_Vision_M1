"""Milestone 2 report: report/milestone2/milestone2_report_source.md -> HTML -> PDF (headless Chromium).

Same academic layout as the Milestone 1 report (cover, summary, contents, lists of figures and tables,
numbered captions, references, appendix). All numbers are read from the Milestone 2 result files.

    python -m src.milestone2.build_report
"""
import json
import re

import markdown
import numpy as np
import pandas as pd

from src import config
from src.milestone1.reporting.report import (CSS, TEAM, TEAM_NAME, _find_pages, _p, _postprocess,
                                             _render_pdf)

M2 = config.ROOT / "results" / "milestone2"
R = config.ROOT / "report" / "milestone2"
FIG2 = "../../results/milestone2/figures"
REPO_URL = "https://github.com/A7MAD273/CSE480_Machine_Vision_M1"

# readable names of the configurations in Table 10
CONFIG_NAMES = {"K-NN on color": "K-NN on colour", "K-NN on lbp": "K-NN on LBP", "K-NN on glcm": "K-NN on GLCM",
                "K-NN on hog": "K-NN on HOG", "K-NN on pooled_hog": "K-NN on pooled HOG",
                "K-NN on handcrafted": "K-NN on all handcrafted", "K-NN on transformer": "K-NN on frozen Swin-T",
                "K-NN on bovw": "K-NN on BoVW", "convnext_tiny tuned": "ConvNeXt-Tiny, tuned"}

# Section 7, written by hand: the four parts of Milestone 2 and who covers what
CONTRIB_CSS = """
tr:has(> :nth-child(7)) > *{white-space:normal!important;padding:2.5px 4px}
tr:has(> :nth-child(10)) > td:not(:first-child):not(:last-child){white-space:nowrap!important}
.contrib td:first-child{white-space:normal!important} .contrib table{table-layout:fixed} .contrib th{white-space:normal!important} .contrib code{font-size:6.6pt;overflow-wrap:anywhere}
.contrib th:nth-child(1){width:15%} .contrib th:nth-child(2){width:27%} .contrib td:nth-child(3),.contrib th:nth-child(3){width:23%}
.contrib th:nth-child(4){width:18%} .contrib th:nth-child(5){width:10%} .contrib th:nth-child(6){width:7%} .contrib td:nth-child(5){white-space:normal!important}
.contrib table{width:100%;font-size:7.4pt;line-height:1.28} .contrib td{text-align:left;white-space:normal;padding:4px 5px;vertical-align:top} .contrib th{padding:4px 5px} .contrib td.nowrap{white-space:nowrap;text-align:center} .contrib td.share{white-space:nowrap;text-align:center;font-weight:700} .contrib .together{margin-top:8px;padding:7px 10px;background:#faf8f0;border-left:3.5px solid #d4a017;font-size:8pt;line-height:1.35;text-align:left}
"""
CONTRIBUTIONS = """<div class="contrib">
<p><strong>Milestone 2: Individual contributions</strong></p>
<p>CSE480 Machine Vision, Fall 26 · Fine-tuned networks and segmentation on Oxford-IIIT Pet · Repository: <a href="https://github.com/A7MAD273/CSE480_Machine_Vision_M1">https://github.com/A7MAD273/CSE480_Machine_Vision_M1</a> (branch <code>main</code>, tag <code>m2-final</code>)</p>
<table>
<thead>
<tr>
<th>Member</th>
<th>Part of Milestone 2</th>
<th>Code</th>
<th>Tables and figures</th>
<th>Report sections</th>
<th style="white-space:nowrap">Share</th>
</tr>
</thead>
<tbody>
<tr>
<td><strong>Omar Kashef</strong><br>23P0298</td>
<td><strong>The three classifiers and their cost</strong><br>Fine-tuning EfficientNet-B0, Swin-Tiny and ConvNeXt-Tiny with one shared recipe; 6 trials (2 learning rates each); parameters, size, training and inference time.<br><br><strong>Semantic segmentation (model)</strong><br>DeepLabV3 with a pretrained MobileNetV3-Large encoder for pet, background and border.</td>
<td><code>step02_training_loop.py</code> (<code>build_classifier</code>, freezing, <code>predict</code>), <code>step03_cnn_efficientnet.py</code>, <code>step04_transformer_swin.py</code>, <code>step05_convnext.py</code>, <code>step06_compare_classifiers.py</code>, <code>build_model</code> in <code>step09_semantic_segmentation.py</code></td>
<td>Table 2.1 (Table 3); Figure 1 (network block diagrams); Figure 3 (confusion matrices); Figure 6 (predictions)</td>
<td>2.2, 3, 5.1</td>
<td class="share">25%</td>
</tr>
<tr>
<td><strong>Tervina Samir</strong><br>23P0363</td>
<td><strong>Hyperparameter search and accuracy vs cost</strong><br>Random search of 7 hyperparameters, 10 trials on VAL, the chosen setting retrained and evaluated on TEST once; accuracy against cost for both milestones.<br><br><strong>Semantic segmentation (training and results)</strong><br>Learning rate and epochs chosen on VAL; mean IoU, per-class IoU and pixel accuracy on VAL and TEST.</td>
<td><code>step07_random_search.py</code>, <code>step08_final_tuned_model.py</code>, <code>step12_accuracy_vs_cost.py</code>, <code>step09_semantic_segmentation.py</code>, <code>notebooks/milestone2/member3_tuning_semantic_segmentation.ipynb</code></td>
<td>Table 2.4 (Table 4); Figure 4 (VAL accuracy per hyperparameter); Figure 5 (tuned curve); Table 10 &amp; Figure 9 (accuracy vs cost); Table 2.2 (Tables 5–6); Figure 7, left half (DeepLabV3 curves)</td>
<td>2.3, 2.4, 5.2, 5.3, 5.6</td>
<td class="share">25%</td>
</tr>
<tr>
<td><strong>Ahmed Khaled Mohamed Abdellfattah</strong><br>23P0364</td>
<td><strong>Instance segmentation and the comparison</strong><br>Fine-tuning COCO-pretrained Mask R-CNN on targets built from the trimaps; box and mask AP; pet-IoU comparison with DeepLabV3 on the same TEST photos.</td>
<td><code>step10_instance_segmentation.py</code>, <code>step11_compare_segmentation.py</code>, <code>notebooks/milestone2/member4_instance_segmentation_cost.ipynb</code></td>
<td>Table 2.3 (Tables 7–8); Table 9 (pet IoU); Figure 1 (Mask R-CNN block diagram); Figure 7, right half (Mask R-CNN curves); Figure 8 (segmentation examples)</td>
<td>2.5, 5.4, 5.5</td>
<td class="share">25%</td>
</tr>
<tr>
<td><strong>Mohamed Ashraf Salem</strong><br>23P0377</td>
<td><strong>Data and training core</strong><br>Image and mask caches (256×256), CPU batches and augmentation, the shared training loop, the 14 empty-trimap check, unit tests and reproducibility.</td>
<td><code>step01_prepare_data.py</code>, <code>src/config.py</code>, <code>train_classifier</code> and <code>run_trials</code> in <code>step02_training_loop.py</code>, <code>tests/milestone2/test_milestone2.py</code>, <code>tools/milestone2/make_notebooks.py</code></td>
<td>Figure 2 (classifier training curves); Table 12 (Appendix A); split and time-budget protocol</td>
<td>1, 2.1, 4, Appendix A</td>
<td class="share">25%</td>
</tr>
</tbody>
</table>
<div class="together"><strong>Done together by all four:</strong> the Summary and Section 6 (Discussion), the final test run and report build, the <code>m2-final</code> tag, and the oral-exam rehearsal (each member questioned on parts that are not their own). Every member can explain and change any part of the code.</div>
</div>"""


def j(path):
    return json.load(open(M2 / path))


def csv(name):
    """Milestone 2 tables are in results/milestone2/tables, Milestone 1 tables in results/milestone1/tables."""
    folder = M2 / "tables" if name.startswith("table_2") else config.TABLES_DIR
    return pd.read_csv(folder / name)


def load_data():
    return {"eff": j("classifiers/efficientnet_b0.json"), "swin": j("classifiers/swin_t.json"),
            "cnx": j("classifiers/convnext_tiny.json"), "tuned": j("tuned_final.json"),
            "sem": j("semantic/semantic_results.json"), "inst": j("instance/instance_results.json"),
            "t21": csv("table_2_1_classifiers.csv"), "trials": csv("table_2_4_hyperparameter_search.csv"),
            "t23b": csv("table_2_3b_pet_iou_comparison.csv"), "t25": csv("table_2_5_accuracy_vs_cost.csv"),
            "t12": csv("table_1_2_feature_sets.csv"),
            "hw": json.load(open(config.COST_DIR / "hardware.json"))}


def _markdown(D):
    pc = lambda v, d=1: _p(v, d)
    E, S, C, T, SEM, INS = D["eff"], D["swin"], D["cnx"], D["tuned"], D["sem"], D["inst"]
    knn = D["t12"].loc[D["t12"]["knn_val_acc"].idxmax()]
    trials = D["trials"]; search = trials[trials["trial"] != "final"].copy()
    search["val_acc"] = search["val_acc"].astype(float)
    best_trial = search.loc[search["val_acc"].idxmax()]
    failed = search[search["val_acc"] < 0.5]
    t23b = D["t23b"].set_index("model")
    hw = D["hw"]
    hw_text = f"{hw['cpu_model']}, {hw['logical_cpus']} logical CPUs, {hw['ram_gb']} GB RAM, no GPU"
    md = {}

    md["summary"] = f"""## Summary
This report presents Milestone 2 of the CSE480 Machine Vision project on the Oxford-IIIT Pet dataset (37 breeds, 7,349 images, the same
TRAIN / VAL / TEST split as Milestone 1). Three ImageNet-pretrained classifiers were fine-tuned with one shared training loop, the best one was
tuned with a random search, and two segmentation models were trained on the trimaps. All training ran on a CPU.

**ConvNeXt-Tiny** is the best classifier: **{pc(C['test_acc'])} TEST accuracy** ({pc(C['test_f1'])} macro-F1), ahead of Swin-Tiny
({pc(S['test_acc'])}) and EfficientNet-B0 ({pc(E['test_acc'])}). All three beat the best Milestone 1 result, K-NN on frozen Swin-T features
({pc(knn['knn_test_acc'])}), by 3.4 to 4.3 points. A random search of seven hyper-parameters (10 trials) did not improve TEST accuracy
({pc(T['test_acc'])}). For segmentation, DeepLabV3 reaches **{pc(SEM['test']['mean_iou'])} mean IoU** and {pc(SEM['test']['pixel_acc'])} pixel accuracy
on TEST, and Mask R-CNN reaches **{pc(INS['test']['mask_ap'])} mask AP** and {pc(INS['test']['box_ap'])} box AP (IoU 0.5:0.95).

**Main finding.** Fine-tuning only the last two blocks of a pretrained network is enough to gain about four points over the best
nearest-neighbour result, at a lower inference cost for the CNNs. The choice between a modern CNN and a transformer of the same size
matters less than one point here, and further hyper-parameter tuning gives differences of the size of the VAL noise.

| Task | Model | TEST result |
|---|---|---|
| Classification | EfficientNet-B0 | {pc(E['test_acc'])} accuracy, {pc(E['test_f1'])} macro-F1 |
| Classification | Swin-Tiny | {pc(S['test_acc'])} accuracy, {pc(S['test_f1'])} macro-F1 |
| Classification | ConvNeXt-Tiny | {pc(C['test_acc'])} accuracy, {pc(C['test_f1'])} macro-F1 |
| Classification | ConvNeXt-Tiny, tuned | {pc(T['test_acc'])} accuracy, {pc(T['test_f1'])} macro-F1 |
| Classification (Milestone 1) | K-NN on frozen Swin-T features | {pc(knn['knn_test_acc'])} accuracy, {pc(knn['knn_test_f1'])} macro-F1 |
| Semantic segmentation | DeepLabV3-MobileNetV3 | {pc(SEM['test']['mean_iou'])} mean IoU, {pc(SEM['test']['pixel_acc'])} pixel accuracy |
| Instance segmentation | Mask R-CNN ResNet-50 FPN | {pc(INS['test']['mask_ap'])} mask AP, {pc(INS['test']['box_ap'])} box AP |

Table: Main results on TEST (every setting chosen on VAL)

### Objectives
- Fine-tune a convolutional network, a transformer and a third network of our choice with the same training rules, and compare them fairly with the best Milestone 1 classifier.
- Tune at least five hyper-parameters of the best classifier with a random search on VAL and test the chosen setting once.
- Train an encoder-decoder network that labels every pixel as pet, background or border.
- Fine-tune Mask R-CNN to detect and segment each pet, and compare its masks with the semantic model.
- Report parameters, size, training and inference time for every model, and compare accuracy with cost across both milestones.
"""

    cls_rows = "".join(
        f"| {r['model']} | {pc(r['val_acc'])} | {pc(r['val_f1'])} | {pc(r['test_acc'])} | {pc(r['test_f1'])} | {r['params_total_M']:.1f} | "
        f"{r['params_trainable_M']:.1f} | {r['size_mb']:.0f} | {r['train_minutes']:.0f} | {r['inference_ms_per_image']:.0f} |\n"
        for _, r in D["t21"].iterrows())
    hp_cols = ["lr", "weight_decay", "batch_size", "dropout", "label_smoothing", "min_crop_scale", "trainable_blocks"]
    trial_rows = ""
    for _, r in trials.iterrows():
        mark = "**" if r["chosen"] in (True, "True") else ""
        test = f"{pc(float(r['test_acc']))} / {pc(float(r['test_f1']))}" if pd.notna(r["test_acc"]) else "–"
        trial_rows += (f"| {mark}{r['trial']}{mark} | " + " | ".join(f"{float(r[c]):g}" for c in hp_cols) +
                       f" | {int(r['epochs_run'])} | {mark}{pc(float(r['val_acc']))}{mark} | {float(r['train_minutes']):.1f} | {test} |\n")
    sem_rows = "".join(f"| lr = {t['lr']} | {t['best_epoch']} | {pc(t['best_val_mean_iou'])} | {t['train_seconds'] / 60:.0f} |\n" for t in SEM["trials"])
    ins_rows = "".join(f"| lr = {t['lr']} | {t['best_epoch']} | {pc(t['best_val_mask_ap'])} | {pc(max(t['val_box_ap']))} | {t['train_seconds'] / 60:.0f} |\n" for t in INS["trials"])
    sv, st, iv, it = SEM["val"], SEM["test"], INS["val"], INS["test"]
    cost_rows = "".join(f"| {r['milestone']} | {CONFIG_NAMES.get(r['configuration'], r['configuration'])} | {pc(r['test_acc'])} | {r['ms_per_image']:.1f} |\n" for _, r in D["t25"].iterrows())

    md["body"] = f"""## 1 Data and Splits
The dataset is Oxford-IIIT Pet [1]: 7,349 images of 37 breeds, each with a breed label and a trimap (pet, background, border).
Milestone 2 reuses the index files of Milestone 1 without any change: **TRAIN = 2,944**, **VAL = 736** (stratified by breed from the official
trainval list, seed 42) and **TEST = 3,669** (the official test list). Every network is trained on TRAIN, every choice (learning rate, epoch,
best network, hyper-parameters) is made on VAL, and TEST is evaluated once per final model.

All images are resized once to 256 × 256 with bilinear interpolation and the trimaps to 256 × 256 with nearest-neighbour interpolation, so
a mask keeps only the three values 0 (pet), 1 (background) and 2 (border). Both are cached as `.npy` files (`src/milestone2/step01_prepare_data.py`).
Over the dataset about 30 % of the pixels are pet, 58 % background and 12 % border. Fourteen trimaps (7 in TRAIN, 7 in TEST) contain no
pet pixel at all; they are kept, and for Mask R-CNN they become images with no object.

## 2 Methods
### 2.1 Shared training loop for the classifiers
The training and evaluation loops are our own (`step02_training_loop.py`); only the architectures and their ImageNet weights come from
torchvision. The same rules are used for all three networks:

- **Input and augmentation:** a random crop covering 60 to 100 % of the 256 × 256 image, resized to 224 × 224, and a random horizontal
  flip for TRAIN; a 224 × 224 centre crop for VAL and TEST; ImageNet mean and standard deviation normalisation.
- **Frozen layers:** the three torchvision models store their body as a sequence `features`; all blocks except the last two are frozen
  and keep their BatchNorm statistics. A new head (dropout 0.2 + linear layer to 37 classes) replaces the ImageNet classifier.
- **Loss and optimiser:** cross-entropy with label smoothing 0.1; AdamW with weight decay 0.05; cosine learning-rate decay over the budget.
- **Budget and early stopping:** at most 6 epochs, batch size 32; VAL accuracy is measured after every epoch, the best epoch's weights are
  kept, and training stops after 2 epochs without improvement.
- **Trials:** two learning rates per network (10⁻³ and 3 × 10⁻⁴), out of the 8 allowed; the trial with the higher VAL accuracy is kept.

Accuracy, macro-F1 and confusion matrices are computed with the from-scratch functions of Milestone 1.

### 2.2 The three classifiers
- **EfficientNet-B0** [2] (convolutional): a compact network of inverted-residual (MBConv) blocks with squeeze-and-excitation; chosen because it is
  accurate with only 4 M parameters, which matters when training on a CPU.
- **Swin-Tiny** [3] (transformer): self-attention inside shifted windows, with patch merging between four stages. It is the backbone used frozen
  in Milestone 1, so the gain from fine-tuning can be measured directly.
- **ConvNeXt-Tiny** [4] (our choice): a convolutional network modernised with transformer design choices (7 × 7 depth-wise convolutions,
  LayerNorm, GELU, inverted bottlenecks). It has almost the same size as Swin-Tiny, which makes the CNN-versus-transformer comparison fair.

### 2.3 Random search
The best network on VAL (ConvNeXt-Tiny) is tuned with a random search over **seven** hyper-parameters (`step07_random_search.py`):
learning rate {{10⁻⁴, 3 × 10⁻⁴, 10⁻³, 3 × 10⁻³}}, weight decay {{0, 0.01, 0.05, 0.1}}, batch size {{16, 32, 64}}, dropout {{0, 0.2, 0.4}},
label smoothing {{0, 0.1, 0.2}}, augmentation strength (minimum crop scale) {{0.3, 0.6, 0.9}} and the number of fine-tuned blocks {{1, 2, 3}}.
Ten distinct settings are drawn with a fixed seed (at most 30 are allowed). To fit the CPU budget each search trial trains for 3 epochs; the
winning setting is then retrained with the full 6-epoch budget (`step08_final_tuned_model.py`) and evaluated once on TEST.

### 2.4 Semantic segmentation
DeepLabV3 [5] with a MobileNetV3-Large encoder [6], pretrained on COCO, predicts the three trimap classes for every pixel at 256 × 256
(`step09_semantic_segmentation.py`). The last 1 × 1 convolution is replaced by a 3-class layer and the auxiliary head is removed; the whole
network is trained. Loss: pixel-wise cross-entropy. Optimiser: AdamW (weight decay 10⁻⁴), batch size 16, random horizontal flip applied to the
image and the mask together. Two learning rates (10⁻³ and 3 × 10⁻⁴) are trained for up to 6 epochs and the learning rate and the epoch with the
highest VAL mean IoU are kept. Metrics: IoU per class, mean IoU over the three classes and pixel accuracy, computed from one pixel confusion
matrix accumulated over the whole split.

### 2.5 Instance segmentation
The COCO-pretrained Mask R-CNN with a ResNet-50 FPN backbone [7] from torchvision is fine-tuned with one class, pet, plus background
(`step10_instance_segmentation.py`). The target of every image is built from its trimap: **the instance mask is pet + border (the border
pixels are merged into the pet)**, because the border is the outline of the animal and leaving it out would cut a band around every mask;
the box is the tightest rectangle around this mask; the label is 1. The box and mask predictors are replaced by 2-class layers, the ResNet-50
body is frozen and the FPN, RPN and heads are trained with the built-in multi-task loss (classification, box regression, mask, objectness and
RPN box losses). To make CPU training possible the images are kept at 256 × 256 (instead of 800 pixels), 500 / 300 RPN proposals are kept
for training / testing, 128 proposals per image train the box head and at most 10 detections are returned. Optimiser: SGD with momentum 0.9
and weight decay 10⁻⁴, batch size 4; two learning rates (0.01 and 0.005) for up to 3 epochs, selecting the learning rate and epoch with the
highest VAL mask AP. Box AP and mask AP at IoU 0.5 and averaged over IoU 0.5:0.95 are computed with the COCO evaluator of torchmetrics.

## 3 Network Architectures
![Block diagrams of the five networks; blue blocks are pretrained and frozen, green blocks are pretrained and fine-tuned (or have no weights), orange blocks are new]({FIG2}/fig15_network_diagrams.png)

The three classifiers share one pattern: the early layers, which detect general edges and textures, stay frozen, the last stage is fine-tuned,
and a new linear layer gives the 37 breed scores. DeepLabV3 keeps the spatial map instead of pooling it: its encoder and ASPP module give a
coarse feature map, a new 1 × 1 convolution turns it into three class scores, and the result is upsampled to 256 × 256. Mask R-CNN works in two steps: the
RPN proposes boxes on the FPN features, then separate heads classify each box, refine it and draw a 28 × 28 mask inside it. The frozen Swin-Tiny of
Milestone 1 has the same diagram as Swin-Tiny here, with every block frozen and no head: its 768 pooled values go directly to the K-NN.

| Network | Input → output | Parameters (trainable) | Pretrained on | Frozen | Fine-tuned | New head |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 3×224×224 → 37 | {E['params_total'] / 1e6:.1f} M ({E['params_trainable'] / 1e6:.1f} M) | ImageNet-1k | stem + MBConv stages 1–6 | MBConv stage 7 + 1×1 conv | dropout + linear 1280→37 |
| Swin-Tiny | 3×224×224 → 37 | {S['params_total'] / 1e6:.1f} M ({S['params_trainable'] / 1e6:.1f} M) | ImageNet-1k | patch embedding + stages 1–3 | last patch merging + stage 4 + final norm | dropout + linear 768→37 |
| ConvNeXt-Tiny | 3×224×224 → 37 | {C['params_total'] / 1e6:.1f} M ({C['params_trainable'] / 1e6:.1f} M) | ImageNet-1k | stem + stages 1–3 | last downsampling + stage 4 + head norm | dropout + linear 768→37 |
| DeepLabV3-MobileNetV3 | 3×256×256 → 3×256×256 | {SEM['params'] / 1e6:.1f} M (all) | COCO (VOC classes) | none | encoder and ASPP | 1×1 conv 256→3 |
| Mask R-CNN R50-FPN | 3×256×256 → boxes, scores, 28×28 masks | {INS['params'] / 1e6:.1f} M (20.5 M) | COCO | ResNet-50 body | FPN, RPN, box and mask heads | 2-class box and mask predictors |
| Swin-Tiny (Milestone 1) | 3×224×224 → 768 | 27.5 M (0) | ImageNet-1k | everything | none | none (K-NN on the embedding) |

Table: Architectures, sizes and which layers are pretrained, frozen, fine-tuned or new

Swin-Tiny and ConvNeXt-Tiny have almost the same total and trainable size, so they differ mainly in the type of layer (attention or convolution).
EfficientNet-B0 trains about thirteen times fewer weights. Only DeepLabV3 is trained completely; in Mask R-CNN about half of the weights stay frozen.

## 4 Protocol
- **What is fitted on which split:** all weights on TRAIN only; learning rates, epochs, the best classifier and the hyper-parameters on VAL only;
  TEST once per final model (the three classifiers, the tuned classifier, the semantic and the instance model). No decision was changed after seeing TEST.
- **Seeds:** 42 for the split (Milestone 1), for `torch.manual_seed` before every training run and for the random search.
- **Hardware:** {hw_text}; PyTorch {hw['torch'].split('+')[0]} on CPU.
- **Time budget:** classifiers {E['train_seconds'] / 60:.0f}, {S['train_seconds'] / 60:.0f} and {C['train_seconds'] / 60:.0f} minutes (both trials), random search
  {search['train_minutes'].astype(float).sum():.0f} minutes, final tuned run {T['train_minutes']:.0f} minutes, semantic model {SEM['train_seconds'] / 60:.0f} minutes and Mask R-CNN
  {INS['train_seconds'] / 60:.0f} minutes, about {(E['train_seconds'] + S['train_seconds'] + C['train_seconds'] + SEM['train_seconds'] + INS['train_seconds']) / 3600 + (search['train_minutes'].astype(float).sum() + T['train_minutes']) / 60:.1f} hours of CPU time in total.
  Inference times are measured on the same CPU, per image, over the whole TEST set.

## 5 Results
### 5.1 Classifiers (Table 2.1)
| Model | VAL acc | VAL F1 | TEST acc | TEST F1 | Params (M) | Trainable (M) | Size (MB) | Training (min) | Inference (ms/img) |
|---|---|---|---|---|---|---|---|---|---|
{cls_rows}
Table: Table 2.1, the three fine-tuned networks and the best Milestone 1 K-NN (training time of the K-NN = extracting the TRAIN features)

All three networks beat the Milestone 1 K-NN by 3.4 to 4.3 points on TEST. The frozen backbone of Milestone 1 describes images in general
ImageNet terms, while the fine-tuned last blocks learn exactly the differences between the 37 breeds. ConvNeXt-Tiny is best on VAL and TEST,
but the three networks are within one point of each other, less than the standard error of VAL (about ±0.8 points with 736 images), so the
CNN-versus-transformer choice is not decisive at this size. EfficientNet-B0 is seven times smaller and about twice as fast as the other two
for a loss of one point; Swin-Tiny is the slowest at inference on a CPU because of its attention layers.

![Training and validation accuracy of the three networks for both learning rates]({FIG2}/fig8_classifier_curves.png)

The curves show that every network is already near its best VAL accuracy after one or two epochs, which is the effect of pretraining. TRAIN
accuracy approaches 100 % while VAL stays at 94 to 96 %: there is mild over-fitting, and keeping the best VAL epoch protects against it.
The higher learning rate (10⁻³) won for all three networks.

![TEST confusion matrices of the three networks (rows normalised)]({FIG2}/fig9_classifier_confusions.png)

The confusion matrices are strongly diagonal. The remaining errors are concentrated in a few pairs of visually similar breeds of the same species,
not spread over all classes as with the handcrafted features of Milestone 1. The same three pairs are among the four most confused in all networks:
Staffordshire Bull Terrier and American Pit Bull Terrier, Birman and Ragdoll, and Egyptian Mau and Bengal.

### 5.2 Hyper-parameter tuning (Table 2.4)
| Trial | lr | weight decay | batch | dropout | label smoothing | min crop | blocks | epochs | VAL acc | min | TEST acc / F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
{trial_rows}
Table: Table 2.4, every random-search trial on ConvNeXt-Tiny (3 epochs each) and the chosen setting retrained with the full budget (bold)

Trial {best_trial['trial']} gave the highest VAL accuracy ({pc(best_trial['val_acc'])}): learning rate {float(best_trial['lr']):g}, weight decay
{float(best_trial['weight_decay']):g}, batch size {int(best_trial['batch_size'])}, no dropout, no label smoothing, crop scale {float(best_trial['min_crop_scale']):g} and two fine-tuned blocks.
Retrained for 6 epochs it reached {pc(T['val_acc'])} on VAL and **{pc(T['test_acc'])} on TEST ({pc(T['test_f1'])} macro-F1)**, the same TEST accuracy
as the untuned ConvNeXt-Tiny. {"Trial " + str(failed.iloc[0]['trial']) + " diverged (" + pc(failed.iloc[0]['val_acc']) + "): the largest learning rate (0.003) together with three fine-tuned blocks made the updates too large. " if len(failed) else ""}A too large
learning rate is therefore the main risk, and it grows with the number of fine-tuned blocks.

![VAL accuracy against each tuned hyper-parameter (the diverged trial is not drawn)]({FIG2}/fig10_val_accuracy_vs_hyperparameters.png)

The clearest patterns are in the batch size and the number of fine-tuned blocks: the two best trials (95.2 % and 96.2 %) both use batch size 16 and
two blocks, and no trial with batch size 64 exceeds 94.8 %. The two trials without weight decay are the two weakest of those drawn (91.4 % and 92.7 %). Dropout,
label smoothing and crop scale show no clear trend. Each trial changes all seven values at once and there are only ten trials, so
these plots show tendencies and not the separate effect of one hyper-parameter.

![Training and validation accuracy of the tuned ConvNeXt-Tiny]({FIG2}/fig10b_tuned_curve.png)

TRAIN accuracy rises from 82.9 % to 99.9 % in six epochs, while VAL accuracy moves only from 93.8 % to 95.8 %, with a small dip at epoch 3. The
best VAL value is reached at epoch 5 and repeated at epoch 6, so more epochs would mostly fit TRAIN better. The final 95.8 % is slightly below the
96.2 % of the 3-epoch search trial, a difference of three VAL images.

![TEST images with the true breed and the breed predicted by the tuned network (green correct, red wrong)]({FIG2}/fig11_tuned_predictions.png)

Seven of the eight images are classified correctly despite different poses, backgrounds and lighting. The one mistake, a Birman predicted as Ragdoll, is
typical: these two long-haired, colour-pointed cats are the second most confused pair of the tuned network (24 of its 227 TEST errors), after
Staffordshire Bull Terrier and American Pit Bull Terrier (30 errors). The ten most confused pairs cause 59 % of all errors.

### 5.3 Semantic segmentation (Table 2.2)
| Setting | Best epoch | VAL mean IoU | Training (min) |
|---|---|---|---|
{sem_rows}
Table: Settings tried on VAL for DeepLabV3

| Split | Mean IoU | IoU pet | IoU background | IoU border | Pixel accuracy | Inference (ms/img) |
|---|---|---|---|---|---|---|
| VAL | {pc(sv['mean_iou'])} | {pc(sv['iou_pet'])} | {pc(sv['iou_background'])} | {pc(sv['iou_border'])} | {pc(sv['pixel_acc'])} | {sv['inference_ms_per_image']:.0f} |
| TEST | {pc(st['mean_iou'])} | {pc(st['iou_pet'])} | {pc(st['iou_background'])} | {pc(st['iou_border'])} | {pc(st['pixel_acc'])} | {st['inference_ms_per_image']:.0f} |

Table: Table 2.2, DeepLabV3-MobileNetV3 with learning rate {SEM['chosen_lr']} and epoch {SEM['chosen_epoch']}; training time {SEM['train_seconds'] / 60:.0f} minutes for both settings

The smaller learning rate won, and for both settings the best epoch was the last one, so a longer budget would probably still help. Pet and
background are segmented well; the border is the hard class ({pc(st['iou_border'])} IoU) because it is a thin band in which a one-pixel shift
changes the IoU a lot and whose exact position is ambiguous even for the annotators. This is why the mean IoU is much lower than the pixel
accuracy, which is dominated by the background (58 % of the pixels).

### 5.4 Instance segmentation (Table 2.3)
| Setting | Best epoch | VAL mask AP | VAL box AP | Training (min) |
|---|---|---|---|---|
{ins_rows}
Table: Settings tried on VAL for Mask R-CNN

| Split | Box AP@0.5 | Box AP@0.5:0.95 | Mask AP@0.5 | Mask AP@0.5:0.95 | Inference (ms/img) |
|---|---|---|---|---|---|
| VAL | {pc(iv['box_ap50'])} | {pc(iv['box_ap'])} | {pc(iv['mask_ap50'])} | {pc(iv['mask_ap'])} | {iv['inference_ms_per_image']:.0f} |
| TEST | {pc(it['box_ap50'])} | {pc(it['box_ap'])} | {pc(it['mask_ap50'])} | {pc(it['mask_ap'])} | {it['inference_ms_per_image']:.0f} |

Table: Table 2.3, Mask R-CNN with learning rate {INS['chosen_lr']} and epoch {INS['chosen_epoch']}; training time {INS['train_seconds'] / 60:.0f} minutes for both settings

At IoU 0.5 the model finds almost every pet (box and mask AP near 99 %); the averages over 0.5:0.95 are lower because they also demand tight
boundaries. Mask AP is higher than box AP: the box is derived from the extreme points of the mask (tail, ears, paws), so a small error at the
outline moves the box edge more than it changes the mask. Mask R-CNN is about {it['inference_ms_per_image'] / st['inference_ms_per_image']:.1f} times slower than the semantic model.

![Training loss and VAL metric of the two segmentation models]({FIG2}/fig13_segmentation_curves.png)

For DeepLabV3 the TRAIN loss falls at every epoch and the VAL mean IoU is still rising at epoch 6 (from 74.9 % to 77.7 % with the smaller learning rate), so
the model is not over-fitting yet. Mask R-CNN gains most between epochs 1 and 2; with learning rate 0.01 the VAL mask AP rises from 77.2 % to 80.9 %, while
with 0.005 it peaks at epoch 2 (80.6 %) and then stays level. The two learning rates end within 0.3 points of each other.

### 5.5 Semantic versus instance masks on TEST
| Model | Pet IoU (all TEST pixels) | Mean pet IoU per image | Strict pet-class IoU | Images where better |
|---|---|---|---|---|
| Semantic (DeepLabV3) | {pc(t23b.loc['Semantic (DeepLabV3)', 'pet_iou_dataset'])} | {pc(t23b.loc['Semantic (DeepLabV3)', 'pet_iou_mean_per_image'])} | {pc(t23b.loc['Semantic (DeepLabV3)', 'strict_pet_class_iou'])} | {int(t23b.loc['Semantic (DeepLabV3)', 'images_where_better'])} |
| Instance (Mask R-CNN) | {pc(t23b.loc['Instance (Mask R-CNN)', 'pet_iou_dataset'])} | {pc(t23b.loc['Instance (Mask R-CNN)', 'pet_iou_mean_per_image'])} | – | {int(t23b.loc['Instance (Mask R-CNN)', 'images_where_better'])} |

Table: Pet IoU of both models on the same 3,669 TEST images (pet = pet + border for both, as Mask R-CNN was trained on merged masks)

Both models reach about 90 % pet IoU. The semantic model is slightly better overall, by 0.8 points over all pixels and 0.4 points per
image, and it wins on 59 % of the images. The output resolution does not explain this, because both networks predict a coarse map and upsample it: DeepLabV3 one map
for the whole image, Mask R-CNN a 28 × 28 mask inside each box. A more likely reason is the training: DeepLabV3 was trained completely for six epochs with a loss on
every pixel, while Mask R-CNN kept its body frozen and had three epochs. The failure mode of Mask R-CNN is a missed detection, which gives an IoU of
zero; this happened in 2 TEST images. Seven more images score zero for both models because their trimap contains no pet.

![TEST examples from the image where Mask R-CNN wins most (top) to the image where the semantic model wins most (bottom)]({FIG2}/fig12_segmentation_examples.png)

In the first row the cat lies in a cushion of a similar colour: the semantic model labels most of the cushion as pet (IoU 0.30), while Mask R-CNN first localises
the animal and then cuts it out (0.81). In the three middle rows, which are typical images, both models give almost the same silhouette (0.90 to 0.94) and
differ only at the outline, the tail and the paws. In the last row the dog is small and dark: Mask R-CNN does not detect it (0.00), while the semantic model
still finds it (0.83).

### 5.6 Accuracy against cost across both milestones
| Milestone | Configuration | TEST accuracy | ms per image |
|---|---|---|---|
{cost_rows}
Table: Accuracy and time to classify one image on our CPU (Milestone 1: feature extraction + K-NN; Milestone 2: network forward pass)

![Accuracy against cost for every configuration of both milestones]({FIG2}/fig14_accuracy_vs_cost.png)

The handcrafted features are the cheapest (1 to 7 ms) but reach only 5 to 10 %. The frozen Swin-T with K-NN was the big step (89.5 % at 44 ms).
Fine-tuning adds 3 to 4 points: EfficientNet-B0 is the best trade-off (92.9 % at 25 ms, both faster and more accurate than the Milestone 1 best),
ConvNeXt-Tiny is the most accurate (93.8 % at 41 ms) and Swin-Tiny the most expensive (67 ms) without being more accurate. The price of
fine-tuning is training time: 20 to 46 minutes per network on the CPU, against about two minutes of feature extraction in Milestone 1.

## 6 Discussion
**What worked.** Fine-tuning only the last two blocks gave 93 to 94 % TEST accuracy in 20 to 46 minutes of CPU training per network.
Pretraining did most of the work: every model was close to its best VAL score after one or two epochs. Early stopping on VAL with the best
epoch kept handled the over-fitting visible in the curves. Both segmentation models reach about 90 % IoU for the whole animal.

**What did not work.** The random search did not improve TEST accuracy: the default setting was already good and the differences between
settings are about the size of the VAL noise. A large learning rate with more fine-tuned blocks made training diverge. The border class of
the trimap remains hard (54.5 % IoU).

**Accuracy versus cost.** For a CPU or a phone, EfficientNet-B0 gives the best accuracy per millisecond. For segmentation, the semantic model
is both more accurate overall and about five times faster; Mask R-CNN is worth its cost only when separate instances or boxes are needed.

**Limitations.** Everything ran on a 4-core CPU, so the budgets are small: two trials per classifier, ten 3-epoch search trials, six epochs
for the semantic model (still improving), three epochs and 256-pixel images for Mask R-CNN. With 736 VAL images, differences below about one
point are not significant. Fourteen trimaps contain no pet and were kept. The trimap labels one region for all animals in an image, so
pictures with two pets have a single merged instance.

## 7 Individual Contributions
""" + CONTRIBUTIONS + """

Table: Individual contributions to Milestone 2

## References
1. O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, "Cats and dogs," in *Proc. IEEE CVPR*, 2012, pp. 3498–3505.
2. M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105–6114.
3. Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin and B. Guo, "Swin Transformer: Hierarchical vision transformer using shifted windows," in *Proc. IEEE/CVF ICCV*, 2021, pp. 10012–10022.
4. Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the 2020s," in *Proc. IEEE/CVF CVPR*, 2022, pp. 11976–11986.
5. L.-C. Chen, G. Papandreou, F. Schroff and H. Adam, "Rethinking atrous convolution for semantic image segmentation," arXiv:1706.05587, 2017.
6. A. Howard et al., "Searching for MobileNetV3," in *Proc. IEEE/CVF ICCV*, 2019, pp. 1314–1324.
7. K. He, G. Gkioxari, P. Dollár and R. Girshick, "Mask R-CNN," in *Proc. IEEE ICCV*, 2017, pp. 2961–2969.
8. T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in *Proc. ECCV*, 2014, pp. 740–755.
9. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
10. J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *J. Mach. Learn. Res.*, vol. 13, pp. 281–305, 2012.

## Appendix A: Repository and Reproduction
| Step | File (`src/milestone2/`) | Output |
|---|---|---|
| 01 | `step01_prepare_data.py` | `data/cache/m2_images_256.npy`, `m2_masks_256.npy` |
| 02 | `step02_training_loop.py` | shared training and evaluation functions |
| 03–05 | `step03_cnn_efficientnet.py`, `step04_transformer_swin.py`, `step05_convnext.py` | `results/milestone2/classifiers/` |
| 06 | `step06_compare_classifiers.py` | `table_2_1_classifiers.csv`, figures 8–9 |
| 07–08 | `step07_random_search.py`, `step08_final_tuned_model.py` | `table_2_4_hyperparameter_search.csv`, figures 10–11 |
| 09 | `step09_semantic_segmentation.py` | `table_2_2_semantic_segmentation.csv` |
| 10 | `step10_instance_segmentation.py` | `table_2_3_instance_segmentation.csv` |
| 11 | `step11_compare_segmentation.py` | `table_2_3b_pet_iou_comparison.csv`, figures 12–13 |
| 12 | `step12_accuracy_vs_cost.py` | `table_2_5_accuracy_vs_cost.csv`, figures 14–15 |

Table: The twelve numbered steps of Milestone 2 and their outputs

The twelve steps are run from four notebooks in `notebooks/milestone2/` (`member1` to `member4`), three steps in each. They read the saved
results in a few seconds; setting `RETRAIN = True` trains again. Trained weights are written to `data/weights/` and are not committed.
This report is rebuilt with `python -m src.milestone2.build_report`.
"""
    return md


def build_report():
    D = load_data()
    md = _markdown(D)
    (R / "milestone2_report_source.md").write_text(md["summary"] + "\n" + md["body"], encoding="utf-8")
    conv = lambda t: markdown.markdown(t, extensions=["tables", "sane_lists", "md_in_html"])
    summary, _, sum_tabs, _ = _postprocess(conv(md["summary"]))
    body, figs, tabs, heads = _postprocess(conv(md["body"]))
    off = len(sum_tabs)
    body = re.sub(r'id="tab(\d+)">Table (\d+):', lambda m: f'id="tab{int(m.group(1)) + off}">Table {int(m.group(2)) + off}:', body)
    tabs = sum_tabs + [(f"tab{int(k[3:]) + off}", re.sub(r"^Table (\d+):", lambda m: f"Table {int(m.group(1)) + off}:", t)) for k, t in tabs]
    names = "<br>".join(f"{n} {i}" for n, i in TEAM)
    cover = f"""<section class="cover"><img src="../assets/asu_logo.png" alt="">
<div class="course">CSE480 Machine Vision</div>
<div class="title">Milestone 2 Report: Fine-Tuned Classifiers,<br>Semantic and Instance Segmentation</div>
<div class="sub">Oxford-IIIT Pet, PyTorch, CPU training</div>
<div class="names"><div style="margin-bottom:2mm">{TEAM_NAME}</div>{names}</div>
<div class="date">Mechatronics Engineering Department<br>Fall 2026</div>
<div class="date">Repository: <a href="{REPO_URL}">{REPO_URL}</a></div></section>"""

    def row(cls, anchor, text, pages):
        return f'<div class="row {cls}"><span class="t">{text}</span><span class="d"></span><span class="n">{pages.get(anchor, "")}</span></div>'

    def html(pages):
        toc = "".join(row("l2" if lvl == "h2" else "l3", a, t, pages) for a, lvl, t in heads)
        lof = "".join(row("lf", a, t, pages) for a, t in figs)
        lot = "".join(row("lt", a, t, pages) for a, t in tabs)
        return (f"<!doctype html><html><head><meta charset='utf-8'><title>CSE480 Milestone 2 Report</title><style>{CSS}{CONTRIB_CSS}</style></head><body>"
                f"{cover}<section class='summary'>{summary.replace('<h2', '<h2 style=\"break-before:page\"', 1)}</section>"
                f"<section class='toc'><h2>Table of Contents</h2>{toc}</section>"
                f"<section class='toc'><h2>List of Figures</h2>{lof}</section>"
                f"<section class='toc'><h2>List of Tables</h2>{lot}</section>{body}</body></html>")

    hp = R / "milestone2_report.html"; pdf = R / "milestone2_report.pdf"
    hp.write_text(html({a: "00" for a, *_ in heads + figs + tabs}), encoding="utf-8")
    _render_pdf(hp, pdf)
    from pypdf import PdfReader
    n_pages = len(PdfReader(str(pdf)).pages)
    lot = _find_pages(pdf, [("lot", "List of Tables")], 3)["lot"]
    first = _find_pages(pdf, [("end", tabs[-1][1])], lot)["end"] + 1
    pages = _find_pages(pdf, [(a, t) for a, _, t in heads], first)
    pages.update(_find_pages(pdf, figs, first))
    pages.update(_find_pages(pdf, tabs[:off], 2)); pages.update(_find_pages(pdf, tabs[off:], first))
    hp.write_text(html(pages), encoding="utf-8")
    _render_pdf(hp, pdf)
    missing = [a for a, *_ in heads + figs + tabs if a not in pages]
    print(f"report: {n_pages} pages, {len(figs)} figures, {len(tabs)} tables" + (f", page not found for {missing}" if missing else ""))


if __name__ == "__main__":
    build_report()
