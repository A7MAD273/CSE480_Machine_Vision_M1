# CSE480 Machine Vision — Milestone 1 Report
**Oxford-IIIT Pet: handcrafted, transformer and bag-of-visual-words features with from-scratch nearest-neighbour classifiers**
Ain Shams University, Faculty of Engineering, Mechatronics — Fall 2026

## 1. Summary
We classify the 37 breeds of Oxford-IIIT Pet (7,349 images) with three feature extractors and our own 1-NN / K-NN.
The **frozen Swin-Tiny backbone** is by far the best representation: **89.5 % TEST accuracy**
(89.2 % macro-F1) with K = 3 and the cosine distance, from 768 features.
All handcrafted descriptors together (colour, LBP, GLCM, HOG, pooled HOG; 2373 features) reach
10.3 %, BoVW (V = 100) 9.5 %; chance is 2.7 %.
Concatenating everything (ALL, 3241 features) *hurts* (75.3 %) because the weak columns dominate
the distance; mRMR with k = 100 recovers 89.3 % using only transformer columns.
**Main finding:** for fine-grained breed recognition with a distance-based classifier, learned features beat every handcrafted
descriptor by a factor of about 8, and adding weak features to a K-NN is harmful unless they are selected.
A secondary finding is that VAL over-estimates handcrafted features because the official trainval/test lists are blocks of
consecutive photos (Section 6.6).

| | features | TEST acc (tuned K-NN) | TEST macro-F1 |
|---|---|---|---|
| Colour | 90 | 5.4 % | 5.3 % |
| LBP | 295 | 6.4 % | 6.3 % |
| GLCM | 80 | 5.5 % | 5.5 % |
| HOG | 1764 | 9.3 % | 8.9 % |
| Pooled HOG | 144 | 6.0 % | 5.9 % |
| All handcrafted | 2373 | 10.3 % | 9.8 % |
| Swin-T backbone | 768 | 89.5 % | 89.2 % |
| BoVW | 100 | 9.5 % | 8.9 % |
| ALL | 3241 | 75.3 % | 74.9 % |

## 2. Data and splits
- Dataset: Oxford-IIIT Pet, 7,349 images, 37 breeds (12 cats, 25 dogs), downloaded from the fast.ai S3 mirror of the official archive
  (identical `images/` and `annotations/`). 3 RGBA images are converted to RGB; no image is unreadable or dropped.
- Image sizes vary from 114×103 to 3264×2606 pixels.
- **TEST** = official `test.txt` (3669 images), never used for any decision.
- Official `trainval.txt` (3680) is split **stratified by breed** with seed 42 and VAL ratio 0.2:
  **TRAIN = 2944**, **VAL = 736** (VAL share per breed 19.8 %–20.4 %).
- Index files: `data/splits/train_indices.npy`, `val_indices.npy`, `test_indices.npy` hold sorted `image_id`s (0–7348, defined in
  `data/dataset_index.csv`). They are created once; every stage loads them, and every feature matrix stores its rows in exactly this order
  (`features/image_ids/<split>_image_ids.npy`, labels in `features/labels/`).

![](../results/figures/dataset_breed_distribution.png)

## 3. Methods
### 3.1 Preprocessing (from scratch)
Mean (3×3), Gaussian (5×5, σ = 1.0) and median (3×3) filters use our own
sliding-window convolution / median with reflect padding. Histogram equalisation (CDF mapping) and contrast stretching (2nd–98th percentile, linear)
use our own 256-bin histogram and act on the V channel of HSV so hue is preserved. Per-image normalisation z-scores each channel and maps it to mean
128, std 48. Resizing uses `cv2.resize` (INTER_AREA). Fixed order: resize → filter → contrast → normalisation.
**Selected configuration: 64x64** (Section 6.1).

### 3.2 Method 1 — handcrafted descriptors (from scratch, one function each)
| Family | Settings (selected) | How chosen | Dim |
|---|---|---|---|
| Colour | mean, std, skewness, excess kurtosis of R,G,B,H,S,V; 16-bin R,G,B histograms; 18-bin hue histogram | bins on VAL (8/16/32, 12/18/36) | 90 |
| Uniform LBP | P = 8, R = 1 (bilinear), 59 bins; full image + 2×2 grid | (P,R) and grid on VAL | 295 |
| GLCM | 64 levels, d = [1, 2, 4, 8], θ = 0/45/90/135°, symmetric; contrast, homogeneity, energy (ASM), correlation, entropy | levels, distances on VAL; angles default | 80 |
| HOG | [-1,0,1] gradients, unsigned, 9 bins with linear vote, 8-px cells, 2×2 blocks stride 1 cell, L2-Hys | cell, bins on VAL; block default | 1764 |
| Pooled HOG | block-averaged HOG, mean-pooled over a 4×4 grid, L2 | grid on VAL | 144 |

Tuning was a coordinate search: one parameter at a time, each family scored alone with 1-NN on VAL (ties → fewer features).
Full table: `results/tables/stage2_descriptor_tuning.csv`.

### 3.3 Method 2 — frozen Swin-Tiny
`timm` `swin_tiny_patch4_window7_224` with Microsoft's official ImageNet-1k weights (`swin_tiny_patch4_window7_224.pth`, GitHub release v1.0.0;
same weights as timm's `.ms_in1k`). Images 224×224, ImageNet mean/std normalisation, classification head removed, global average pool of the
final LayerNorm output → **768-D** per image. Frozen (eval mode, no gradients). Cached once in `features/transformer/`.
Chosen over DeiT-S and ViT-B/16 for its higher ImageNet-1k accuracy at similar (DeiT-S) or ~4× lower (ViT-B/16) cost on a CPU — a reasoned choice,
not a VAL experiment.

### 3.4 Method 3 — bag of visual words
OpenCV SIFT on 224×224 greyscale images (all keypoints; mean 319, min 25 per image). Vocabulary:
k-means (scikit-learn, seed 42, n_init 1, ≤100 iterations) on at most 200 random descriptors per **TRAIN** image (539,591 descriptors).
Every descriptor is assigned to its nearest word (our Euclidean code); histograms are L1-normalised. **V = 100** chosen on VAL from {100, 200, 500} (Section 6.3).

### 3.5 Feature matrices and dictionary
For each split and each of colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, transformer, BoVW and ALL (= handcrafted | transformer | BoVW,
3241 columns) a float32 matrix `features/<group>/<name>_<split>_X.npy` (rows = images in split order). Concatenation checks that
image ids agree; all matrices are validated for shape, id alignment, labels and NaN/Inf.
`features/feature_dictionary.json` schema:

| field | meaning |
|---|---|
| `index` | column index in X_ALL (0-based) |
| `name` | unique feature name |
| `method` | handcrafted | transformer | bovw |
| `family` | color | lbp | glcm | hog | pooled_hog | transformer | bovw |
| `computation` | how the value is computed |
| `preprocessing` | preprocessing applied to the image before this feature |
| `resolution` | image size the feature was computed on |
| `matrix` | the per-method matrix that contains this column |
| `index_in_matrix` | column index inside that matrix |

plus `matrices` (for each matrix: file pattern, column count, its column range in X_ALL) and `order_of_all`. A validator checks the dictionary against every file.

### 3.6 mRMR
`mrmr_selection` 0.2.8, `mrmr_classif`. Relevance: ANOVA F-statistic; redundancy: absolute Pearson correlation;
combined as a **ratio** (relevance / mean redundancy with the already-selected features). Greedy, fitted on TRAIN raw values of ALL;
the selected indices are applied unchanged to VAL/TEST and the original values are passed to the classifier. k ∈ {20, 50, 100}, chosen on VAL.

### 3.7 Classifiers
Features standardised with TRAIN mean/std (std 0 → 1). Distances are computed per batch of queries with matrix products
(Euclidean √(‖q‖²+‖t‖²−2q·t); cosine 1 − q̂·t̂); no loop over pairs. 1-NN: Euclidean. K-NN: uniform majority vote; ties are broken by taking, among the tied
classes, the class of the nearest neighbour. Grid on VAL: K ∈ {3, 5, 9, 15} × {Euclidean, cosine}; ties → smaller K, then Euclidean. The chosen setting is
evaluated once on TEST. Accuracy, macro-F1 and confusion matrices are our own code.

## 4. Network architecture — frozen backbone
![](../results/figures/transformer_architecture.png)

| block | output (for one image) | status |
|---|---|---|
| patch_embed (4x4 patches, linear 48->96) | 56×56×96 | pretrained, frozen |
| stage 1 (2 Swin blocks) | 56×56×96 | pretrained, frozen |
| stage 2 (2 Swin blocks) | 28×28×192 | pretrained, frozen |
| stage 3 (6 Swin blocks) | 14×14×384 | pretrained, frozen |
| stage 4 (2 Swin blocks) | 7×7×768 | pretrained, frozen |
| final LayerNorm | 7×7×768 | pretrained, frozen |
| global average pool (head removed) | 768 | pretrained, frozen |

Input 3×224×224; 27,519,354 parameters, all pretrained and frozen; no new layers or head were attached (the 1000-class head was removed);
the output is the pooled 768-D vector used as features.

## 5. Protocol
- Fitted on TRAIN only: standardisation statistics, k-means vocabulary, mRMR selector, K-NN reference set.
- Decided on VAL only: preprocessing configuration, descriptor parameters, vocabulary size, K and distance per feature set, mRMR k.
- TEST: evaluated once per final setting after all decisions were frozen.
- Seeds: split 42, SIFT subsample 42, k-means 42 (`config/*.json`).
- Hardware: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, 15.7 GB RAM, GPU: none (CPU only); Python 3.13.18, NumPy 2.5.3, PyTorch 2.15.0+cu132. Total compute ≈ 25 minutes for all stages.
- Every stage writes an append-only log (`docs/experiment_log.md`).

## 6. Results
### 6.1 Table 1.1 — Preprocessing (one change at a time; all handcrafted features, 1-NN, VAL)
| Exp | configuration | VAL acc | features | ms / image |
|---|---|---|---|---|
| B0 | 128x128 | 15.49 % | 3061 | 19.6 |
| F1 | 128x128 + mean | 11.82 % | 3061 | 23.7 |
| F2 | 128x128 + gaussian | 11.41 % | 3061 | 22.8 |
| F3 | 128x128 + median | 13.59 % | 3061 | 22.9 |
| C1 | 128x128 + hist_eq | 13.72 % | 3061 | 19.7 |
| C2 | 128x128 + stretch | 14.13 % | 3061 | 19.5 |
| N1 | 128x128 + per_image | 14.54 % | 3061 | 19.5 |
| R1 | 96x96 | 15.22 % | 2197 | 11.4 |
| R2 | 64x64 | 15.62 % | 1621 | 7.5 |

![](../results/figures/fig2_preprocessing_val_accuracy.png)

Every filter, contrast change and normalisation **lowered** VAL accuracy: smoothing removes the fur micro-texture that LBP/GLCM measure (LBP alone
14.9 % → 13.5 % with the Gaussian), and equalisation/normalisation distort the colour statistics
(colour alone 10.6 % → 9.5 %). Only 64×64 beat the baseline, by one image out of 736 — well within the
±1.3-point standard error — so the honest reading is "64×64 is not worse"; it is also 2.6× faster and
47 % smaller. Following the rule fixed before the experiment, **64x64** was selected.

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
| V | VAL 1-NN | k-means s | matrix MB |
|---|---|---|---|
| 100 | 7.07 % | 24.3 | 2.80 |
| 200 | 6.11 % | 40.1 | 5.61 |
| 500 | 5.98 % | 91.6 | 14.02 |

Larger vocabularies give sparser histograms (≈319 keypoints spread over up to 500 words), so distances become noisier; V = 100 is best and cheapest.

### 6.4 Table 1.2 — Feature sets
| Feature set | features | 1-NN VAL | 1-NN TEST | K-NN | K-NN VAL | VAL F1 | K-NN TEST | TEST F1 |
|---|---|---|---|---|---|---|---|---|
| Colour | 90 | 11.7 % | 5.1 % | K=9, cosine | 12.1 % | 11.8 % | 5.4 % | 5.3 % |
| LBP | 295 | 12.8 % | 6.1 % | K=3, euclidean | 12.2 % | 11.9 % | 6.4 % | 6.3 % |
| GLCM | 80 | 9.0 % | 5.5 % | K=3, euclidean | 9.0 % | 9.1 % | 5.5 % | 5.5 % |
| HOG | 1764 | 9.6 % | 6.0 % | K=15, cosine | 13.0 % | 12.6 % | 9.3 % | 8.9 % |
| Pooled HOG | 144 | 9.0 % | 5.0 % | K=3, cosine | 9.5 % | 9.3 % | 6.0 % | 5.9 % |
| All handcrafted | 2373 | 13.7 % | 8.0 % | K=15, cosine | 16.3 % | 15.6 % | 10.3 % | 9.8 % |
| Swin-T backbone | 768 | 88.6 % | 87.6 % | K=3, cosine | 91.3 % | 91.2 % | 89.5 % | 89.2 % |
| BoVW | 100 | 7.1 % | 6.2 % | K=15, cosine | 12.2 % | 11.3 % | 9.5 % | 8.9 % |
| ALL | 3241 | 68.1 % | 68.2 % | K=5, cosine | 81.4 % | 80.8 % | 75.3 % | 74.9 % |

The transformer dominates (89.5 % TEST); the best single handcrafted family is HOG (9.3 %).
ALL is worse than the transformer alone because K-NN weighs all 3241 standardised columns equally and 2473 of them are weak.
Tuned K-NN improves on 1-NN for most sets, most for ALL (68.2 % → 75.3 %).

![](../results/figures/fig6_confusion_transformer_test.png)
![](../results/figures/fig6_confusion_handcrafted_test.png)

The transformer's largest TEST confusions (true → predicted, count) are Bengal → Egyptian_Mau (25), Ragdoll → Birman (20), Abyssinian → Bengal (20), Russian_Blue → British_Shorthair (19), american_pit_bull_terrier → staffordshire_bull_terrier (19), British_Shorthair → Russian_Blue (16): visually similar breeds, mostly cats with similar coat colour or pattern. The handcrafted confusion matrix is spread almost uniformly off the diagonal, i.e. the errors are not between similar breeds but close to random.

### 6.5 Table 1.3 — K-NN grid (VAL accuracy; TEST only for the chosen setting)
| Feature set | K | distance | VAL acc | chosen | TEST acc |
|---|---|---|---|---|---|
| Colour | 3 | euclidean | 11.82 % |  | – |
| Colour | 5 | euclidean | 10.87 % |  | – |
| Colour | 9 | euclidean | 10.60 % |  | – |
| Colour | 15 | euclidean | 10.46 % |  | – |
| Colour | 3 | cosine | 11.82 % |  | – |
| Colour | 5 | cosine | 11.41 % |  | – |
| Colour | 9 | cosine | 12.09 % | ✓ | 5.40 % |
| Colour | 15 | cosine | 11.96 % |  | – |
| LBP | 3 | euclidean | 12.23 % | ✓ | 6.38 % |
| LBP | 5 | euclidean | 12.09 % |  | – |
| LBP | 9 | euclidean | 11.55 % |  | – |
| LBP | 15 | euclidean | 12.09 % |  | – |
| LBP | 3 | cosine | 12.09 % |  | – |
| LBP | 5 | cosine | 11.96 % |  | – |
| LBP | 9 | cosine | 10.05 % |  | – |
| LBP | 15 | cosine | 10.87 % |  | – |
| GLCM | 3 | euclidean | 8.97 % | ✓ | 5.45 % |
| GLCM | 5 | euclidean | 8.97 % |  | – |
| GLCM | 9 | euclidean | 7.47 % |  | – |
| GLCM | 15 | euclidean | 7.88 % |  | – |
| GLCM | 3 | cosine | 7.74 % |  | – |
| GLCM | 5 | cosine | 7.61 % |  | – |
| GLCM | 9 | cosine | 7.47 % |  | – |
| GLCM | 15 | cosine | 6.25 % |  | – |
| HOG | 3 | euclidean | 9.92 % |  | – |
| HOG | 5 | euclidean | 8.97 % |  | – |
| HOG | 9 | euclidean | 8.02 % |  | – |
| HOG | 15 | euclidean | 8.29 % |  | – |
| HOG | 3 | cosine | 12.36 % |  | – |
| HOG | 5 | cosine | 11.96 % |  | – |
| HOG | 9 | cosine | 11.41 % |  | – |
| HOG | 15 | cosine | 13.04 % | ✓ | 9.27 % |
| Pooled HOG | 3 | euclidean | 8.29 % |  | – |
| Pooled HOG | 5 | euclidean | 8.02 % |  | – |
| Pooled HOG | 9 | euclidean | 6.66 % |  | – |
| Pooled HOG | 15 | euclidean | 8.29 % |  | – |
| Pooled HOG | 3 | cosine | 9.51 % | ✓ | 6.00 % |
| Pooled HOG | 5 | cosine | 8.83 % |  | – |
| Pooled HOG | 9 | cosine | 7.74 % |  | – |
| Pooled HOG | 15 | cosine | 7.61 % |  | – |
| All handcrafted | 3 | euclidean | 13.45 % |  | – |
| All handcrafted | 5 | euclidean | 13.32 % |  | – |
| All handcrafted | 9 | euclidean | 11.82 % |  | – |
| All handcrafted | 15 | euclidean | 10.73 % |  | – |
| All handcrafted | 3 | cosine | 14.67 % |  | – |
| All handcrafted | 5 | cosine | 15.08 % |  | – |
| All handcrafted | 9 | cosine | 14.95 % |  | – |
| All handcrafted | 15 | cosine | 16.30 % | ✓ | 10.30 % |
| Swin-T backbone | 3 | euclidean | 89.81 % |  | – |
| Swin-T backbone | 5 | euclidean | 89.67 % |  | – |
| Swin-T backbone | 9 | euclidean | 88.99 % |  | – |
| Swin-T backbone | 15 | euclidean | 87.64 % |  | – |
| Swin-T backbone | 3 | cosine | 91.30 % | ✓ | 89.48 % |
| Swin-T backbone | 5 | cosine | 91.03 % |  | – |
| Swin-T backbone | 9 | cosine | 91.17 % |  | – |
| Swin-T backbone | 15 | cosine | 90.76 % |  | – |
| BoVW | 3 | euclidean | 7.61 % |  | – |
| BoVW | 5 | euclidean | 7.34 % |  | – |
| BoVW | 9 | euclidean | 7.88 % |  | – |
| BoVW | 15 | euclidean | 8.56 % |  | – |
| BoVW | 3 | cosine | 8.97 % |  | – |
| BoVW | 5 | cosine | 9.38 % |  | – |
| BoVW | 9 | cosine | 9.92 % |  | – |
| BoVW | 15 | cosine | 12.23 % | ✓ | 9.48 % |
| ALL | 3 | euclidean | 72.96 % |  | – |
| ALL | 5 | euclidean | 75.27 % |  | – |
| ALL | 9 | euclidean | 75.14 % |  | – |
| ALL | 15 | euclidean | 74.73 % |  | – |
| ALL | 3 | cosine | 76.49 % |  | – |
| ALL | 5 | cosine | 81.39 % | ✓ | 75.31 % |
| ALL | 9 | cosine | 81.11 % |  | – |
| ALL | 15 | cosine | 80.71 % |  | – |

![](../results/figures/fig4_val_accuracy_vs_k.png)

Cosine wins for 7 of 9 feature sets. After standardisation, images with strong edges or many keypoints have
longer vectors; cosine compares only the profile, which suits HOG (edge strength varies with lighting), BoVW (sparse histograms) and the transformer
embedding. LBP and GLCM are low-dimensional and their absolute values are meaningful, so Euclidean is as good or slightly better there.
Strong features prefer small K (transformer K = 3), weak, noisy ones larger K (HOG, BoVW, handcrafted K = 15).

### 6.6 Why VAL over-estimates handcrafted features
The official lists are blocks of consecutive image numbers (e.g. Abyssinian 1–9 test, 10–19 trainval); consecutive numbers often come from the same photo
session. Our VAL is a random part of trainval, so many VAL images have a "sibling" (number ±3) in TRAIN; TEST images do not. Among VAL images correctly
classified by colour 1-NN, 35 % had a sibling as nearest neighbour vs 6 % expected by chance.
This explains VAL→TEST drops such as colour 11.7 % → 5.1 %, while the transformer is stable
(88.6 % → 87.6 %). TEST was still never used for a decision.

### 6.7 Table 1.4 — Feature selection (mRMR on ALL, K-NN setting of ALL from Table 1.3)
| k | K-NN | VAL acc | TEST acc | TEST F1 | selection s | #handcrafted | #transformer | #BoVW | chosen |
|---|---|---|---|---|---|---|---|---|---|
| 20 | K=5, cosine | 79.21 % | 78.74 % | 78.16 % | 9.8 | 0 | 20 | 0 |  |
| 50 | K=5, cosine | 86.96 % | 87.24 % | 86.98 % | 17.5 | 0 | 50 | 0 |  |
| 100 | K=5, cosine | 88.59 % | 89.29 % | 89.08 % | 33.7 | 0 | 100 | 0 | ✓ |

![](../results/figures/fig5_mrmr_val_accuracy.png)

mRMR selects only transformer columns: their F-statistics are far higher than any handcrafted or BoVW column. Keeping 100 of 3241
columns raises TEST accuracy from 75.3 % (ALL) to 89.3 % and cuts prediction time from
0.221 to 0.017 ms per image. Accuracy still rises at k = 100, so the optimum may lie above the allowed grid.

### 6.8 Table 1.5 — Cost (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, 15.7 GB RAM, GPU: none (CPU only))
| category | item | extraction ms/img | memory MB | selection s | predict ms/img |
|---|---|---|---|---|---|
| feature extraction | Colour | 2.95 | 2.52 | – | 0.018 |
| feature extraction | LBP | 1.20 | 8.27 | – | 0.029 |
| feature extraction | GLCM | 1.96 | 2.24 | – | 0.024 |
| feature extraction | HOG | 0.34 | 49.45 | – | 0.117 |
| feature extraction | Pooled HOG | 0.52 | 4.04 | – | 0.021 |
| feature extraction | All handcrafted | 6.61 | 66.53 | – | 0.154 |
| feature extraction | Swin-T backbone (frozen) | 44.04 | 130.58 | – | 0.047 |
| feature extraction | BoVW (SIFT + V=100) | 13.00 | 2.85 | – | 0.017 |
| mRMR | mRMR k=20 | – | 0.56 | 9.8 | 0.013 |
| mRMR | mRMR k=50 | – | 1.40 | 17.5 | 0.015 |
| mRMR | mRMR k=100 | – | 2.80 | 33.7 | 0.017 |
| K-NN on ALL | K=1, euclidean | – | 36.40 | – | 0.171 |
| K-NN on ALL | K=1, cosine | – | 36.40 | – | 0.193 |
| K-NN on ALL | K=3, euclidean | – | 36.40 | – | 0.164 |
| K-NN on ALL | K=3, cosine | – | 36.40 | – | 0.193 |
| K-NN on ALL | K=5, euclidean | – | 36.40 | – | 0.167 |
| K-NN on ALL | K=5, cosine | – | 36.40 | – | 0.200 |
| K-NN on ALL | K=9, euclidean | – | 36.40 | – | 0.184 |
| K-NN on ALL | K=9, cosine | – | 36.40 | – | 0.238 |
| K-NN on ALL | K=15, euclidean | – | 36.40 | – | 0.211 |
| K-NN on ALL | K=15, cosine | – | 36.40 | – | 0.250 |

Memory = float32 feature matrices for all 7,349 images (+ model weights or vocabulary where relevant); see `memory_note` in the CSV. All times are measured.
Swin-T extraction (44 ms/image on 4 CPU cores) is ~7× slower than all
handcrafted descriptors together, but its 768-D vectors make prediction faster than the 2373-D handcrafted vectors.

![](../results/figures/cost_extraction_time.png)

## 7. Discussion
**What worked:** the frozen transformer (89–91 % with no training); cosine distance for high-dimensional or histogram features; mRMR to remove weak columns
from ALL; tuned K over 1-NN for noisy features.
**What did not:** every smoothing, contrast and normalisation step (they remove the texture/colour cues the descriptors rely on); larger BoVW
vocabularies; naive concatenation (ALL).
**Accuracy vs cost:** handcrafted features are cheap (6.6 ms/image) but about 8× less accurate; the transformer costs
44 ms/image and 109 MB of weights and is the clear winner; mRMR-100 gives the transformer's accuracy with 100 columns.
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
