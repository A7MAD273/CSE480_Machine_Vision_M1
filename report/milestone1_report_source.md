## Summary
This report presents Milestone 1 of the CSE480 Machine Vision project, in which the 37 breeds of the Oxford-IIIT Pet dataset
(7,349 images) are classified with three feature extraction methods and nearest-neighbour classifiers written from scratch.
The frozen **Swin-Tiny backbone** is by far the best representation: **89.5 % TEST accuracy**
(89.2 % macro-F1) with K = 3 and the cosine distance, from 768 features.
All handcrafted descriptors together (colour, LBP, GLCM, HOG, pooled HOG; 2373 features) reach
10.3 %, and the bag of visual words (V = 100) 9.5 %; chance is 2.7 %.
Concatenating everything (ALL, 3241 features) *lowers* accuracy to 75.3 % because the weak columns dominate
the distance; mRMR with k = 100 recovers 89.3 % using transformer columns only.

**Main finding.** For fine-grained breed recognition with a distance-based classifier, learned features beat every handcrafted
descriptor by a factor of about 9, and adding weak features to a K-NN is harmful unless they are selected.
A secondary finding is that VAL over-estimates handcrafted features, because the official trainval/test lists are blocks of
consecutive photos (Section 5.7).

| Feature set | Features | TEST accuracy (tuned K-NN) | TEST macro-F1 |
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

Table: Main results on TEST (K and distance chosen on VAL)

### Objectives
- Choose preprocessing steps and justify them by their measured effect on the features.
- Implement colour statistics, LBP, GLCM and HOG from scratch and document every feature in a feature dictionary.
- Extract features from a frozen pretrained transformer backbone and build a bag-of-visual-words representation.
- Select features from the concatenated matrix with mRMR and interpret the selected features.
- Implement 1-NN and K-NN from scratch and tune K and the distance with a grid search on VAL.
- Run leakage-free experiments with fixed splits and seeds, and report the cost of every method honestly.

## 1 Data and Splits
### 1.1 Dataset
The Oxford-IIIT Pet dataset [1] contains 7,349 images of 37 breeds (12 cat and 25 dog breeds). It was downloaded from the fast.ai
S3 mirror of the official archive (identical `images/` and `annotations/`). 3 RGBA images are converted to RGB;
no image is unreadable or dropped. Image sizes vary from 114×103 to
3264×2606 pixels.

![One example image from every third breed](../results/figures/dataset_examples.png)

The examples show why the task is fine-grained: the pets appear in very different poses, scales, backgrounds and lighting, while
neighbouring breeds differ only in details of the coat, ears or face. A descriptor therefore has to ignore large nuisance variation
and still capture small differences in texture and shape.

### 1.2 Splits and index files
- **TEST** is the official `test.txt` (3669 images) and was never used for any decision.
- The official `trainval.txt` (3680 images) is split **stratified by breed** with seed
  42 and VAL ratio 0.2: **TRAIN = 2944**, **VAL = 736**
  (VAL share per breed 19.8 % to 20.4 %).
- The index files `data/splits/train_indices.npy`, `val_indices.npy` and `test_indices.npy` hold the sorted `image_id`s (0 to 7348, defined in
  `data/dataset_index.csv`). They are created once and every stage loads them. Every feature matrix stores its rows in exactly this order
  (`features/image_ids/<split>_image_ids.npy`, labels in `features/labels/`).

| Split | Source | Images | Used for |
|---|---|---|---|
| TRAIN | 80 % of official trainval, stratified | 2944 | fitting (scaler, vocabulary, mRMR, K-NN reference set) |
| VAL | 20 % of official trainval, stratified | 736 | every decision (preprocessing, parameters, K, distance, k) |
| TEST | official test list | 3669 | one final evaluation per chosen setting |

Table: Data splits

![Images per breed in TRAIN, VAL and TEST](../results/figures/dataset_breed_distribution.png)

The split is balanced: every breed has 74 to 80 TRAIN, 19 to 20 VAL and
88 to 100 TEST images, so accuracy and macro-F1 are close to each other throughout this report and no class weighting is needed.

## 2 Methods
### 2.1 Preprocessing (from scratch)
Mean (3×3), Gaussian (5×5, σ = 1.0)
and median (3×3) filters use our own sliding-window convolution and median with reflect padding [12].
Histogram equalisation (CDF mapping) and contrast stretching (2nd to 98th percentile, linear) use our own 256-bin histogram and act on the
V channel of HSV, so that hue is preserved. Per-image normalisation z-scores each channel and maps it to mean 128 and
standard deviation 48. Resizing uses `cv2.resize` (INTER_AREA). The order is fixed: resize, filter, contrast, normalisation.
Each step was tested alone against the baseline (Section 5.1); the **selected configuration is 64x64** without any filter.

### 2.2 Method 1: handcrafted descriptors (from scratch)
| Family | Settings (selected) | How chosen | Dim |
|---|---|---|---|
| Colour | mean, std, skewness, excess kurtosis of R, G, B, H, S, V; 16-bin R, G, B histograms; 18-bin hue histogram | bins on VAL (8/16/32, 12/18/36) | 90 |
| Uniform LBP [3] | P = 8, R = 1 (bilinear), 59 bins; full image + 2×2 grid | (P, R) and grid on VAL | 295 |
| GLCM [4] | 64 levels, d = [1, 2, 4, 8], θ = 0/45/90/135°, symmetric; contrast, homogeneity, energy (ASM), correlation, entropy | levels and distances on VAL; angles default | 80 |
| HOG [5] | [-1, 0, 1] gradients, unsigned, 9 bins with linear vote, 8-px cells, 2×2 blocks with stride 1 cell, L2-Hys | cell and bins on VAL; block default | 1764 |
| Pooled HOG | block-averaged HOG, mean-pooled over a 4×4 grid, L2 | grid on VAL | 144 |

Table: Handcrafted descriptors and their selected settings

Each descriptor is one function. The parameters were tuned with a coordinate search: one parameter at a time, each family scored alone
with 1-NN on VAL, ties broken towards fewer features (full table in `results/tables/stage2_descriptor_tuning.csv`).

![Descriptor parameter search on VAL (dark bar = selected value)](../results/figures/stage2_descriptor_tuning.png)

Most parameters move VAL accuracy by only one or two points (for example the HOG orientation bins: 0.8 % between the best and the
worst value). The largest effect is the LBP (P, R): the worst value ((16, 2)) gives 7.7 % against
12.6 % for the best. When values tie, the smaller descriptor was kept, which is why LBP uses a 2×2 grid (295
features) instead of the 4×4 grid with more than three times as many features.

### 2.3 Method 2: frozen Swin-Tiny backbone
`timm` [10] `swin_tiny_patch4_window7_224` [2] with Microsoft's official ImageNet-1k [11] weights (`swin_tiny_patch4_window7_224.pth`,
GitHub release v1.0.0; the same weights as timm's `.ms_in1k`). Images are resized to 224×224 and normalised with the ImageNet mean and std.
The classification head is removed and the final LayerNorm output is averaged over the 7×7 positions, which gives a **768-D** vector per image.
The network is frozen (eval mode, no gradients) and the features are cached once in `features/transformer/`. Swin-T was chosen over DeiT-S and
ViT-B/16 for its higher published ImageNet-1k accuracy at a similar (DeiT-S) or about 4× lower (ViT-B/16) cost on a CPU; this is a reasoned
choice, not a VAL experiment.

### 2.4 Method 3: bag of visual words
OpenCV SIFT [6] is run on 224×224 greyscale images (all keypoints; mean 319, minimum 25 per image).
The vocabulary is fitted with k-means (scikit-learn, seed 42, n_init 1, at most 100 iterations) on at most 200 random descriptors per **TRAIN**
image (539,591 descriptors). Every descriptor is assigned to its nearest word with our own Euclidean code, and the
histograms are L1-normalised [7]. **V = 100** was chosen on VAL from {100, 200, 500} (Section 5.4).

### 2.5 Feature matrices and dictionary
For each split and each of colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, transformer, BoVW and ALL (handcrafted, transformer and BoVW
concatenated, 3241 columns) there is a float32 matrix `features/<group>/<name>_<split>_X.npy` whose rows are the images in split order.
Concatenation checks that the image ids agree, and every matrix is validated for shape, id alignment, labels and NaN/Inf values.
Every column is documented in `features/feature_dictionary.json`:

| Field | Meaning |
|---|---|
| `index` | column index in X_ALL (0-based) |
| `name` | unique feature name |
| `method` | handcrafted / transformer / bovw |
| `family` | color / lbp / glcm / hog / pooled_hog / transformer / bovw |
| `computation` | how the value is computed |
| `preprocessing` | preprocessing applied to the image before this feature |
| `resolution` | image size the feature was computed on |
| `matrix` | the per-method matrix that contains this column |
| `index_in_matrix` | column index inside that matrix |

Table: Schema of one column entry in feature_dictionary.json

Besides the column list, the file holds `matrices` (for each matrix: file pattern, column count and its column range in X_ALL) and
`order_of_all`. A validator checks the dictionary against every matrix file.

### 2.6 Feature selection: mRMR
`mrmr_selection` 0.2.8 (`mrmr_classif`) [8]. Relevance is the ANOVA F-statistic, redundancy is the
absolute Pearson correlation, and they are combined as a **ratio** (relevance divided by the mean redundancy with the already selected features).
The selector is greedy and fitted on the raw TRAIN values of ALL; the selected indices are applied unchanged to VAL and TEST, and the original
values are passed to the classifier. k ∈ {20, 50, 100} was chosen on VAL.

### 2.7 Classifiers: 1-NN and K-NN (from scratch)
Features are standardised with the TRAIN mean and std (a std of 0 is replaced by 1). Distances are computed per batch of queries with matrix
products (Euclidean √(‖q‖² + ‖t‖² − 2 q·t); cosine 1 − q̂·t̂), without a loop over pairs. 1-NN uses the Euclidean distance [9]. K-NN uses a uniform
majority vote; ties are broken by taking, among the tied classes, the class of the nearest neighbour. The grid on VAL is
K ∈ {3, 5, 9, 15} × {Euclidean, cosine}, with ties broken towards the smaller K and then Euclidean. The chosen setting is evaluated once on TEST.
Accuracy, macro-F1 and the confusion matrices are our own code.

## 3 Network Architecture: Frozen Backbone
![Block diagram of the frozen Swin-Tiny feature extractor](../results/figures/transformer_architecture.png)

The image passes through a patch embedding and four Swin stages that halve the spatial size and double the channels, so the 224×224 input
becomes a 7×7×768 map. Global average pooling turns this map into one 768-D vector per image, which is used directly as the feature vector.

| Block | Output (one image) | Status |
|---|---|---|
| patch_embed (4x4 patches, linear 48->96) | 56×56×96 | pretrained, frozen |
| stage 1 (2 Swin blocks) | 56×56×96 | pretrained, frozen |
| stage 2 (2 Swin blocks) | 28×28×192 | pretrained, frozen |
| stage 3 (6 Swin blocks) | 14×14×384 | pretrained, frozen |
| stage 4 (2 Swin blocks) | 7×7×768 | pretrained, frozen |
| final LayerNorm | 7×7×768 | pretrained, frozen |
| global average pool (head removed) | 768 | pretrained, frozen |

Table: Layers of the backbone with output sizes

Input 3×224×224; 27,519,354 parameters, all pretrained and frozen. No new layers or head were attached (the 1000-class ImageNet head
was removed); the output is the pooled 768-D vector used as features.

## 4 Protocol
| Item | Value |
|---|---|
| Fitted on TRAIN only | standardisation statistics, k-means vocabulary, mRMR selector, K-NN reference set |
| Decided on VAL only | preprocessing configuration, descriptor parameters, vocabulary size, K and distance per feature set, mRMR k |
| TEST | evaluated once per final setting, after all decisions were frozen |
| Seeds | split 42, SIFT subsample 42, k-means 42 (`config/*.json`) |
| Hardware | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, 15.7 GB RAM, GPU: none (CPU only) |
| Software | Python 3.13.18, NumPy 2.5.3, PyTorch 2.15.0+cu132 |
| Time budget | about 25 minutes of compute for all stages on the hardware above |
| Logging | every stage appends to `docs/experiment_log.md` |

Table: Experimental protocol

## 5 Results
### 5.1 Table 1.1: Preprocessing
| Exp | Configuration | VAL acc | Features | ms / image |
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

Table: Table 1.1, one preprocessing change at a time (all handcrafted features, 1-NN, VAL)

Every filter, contrast change and normalisation **lowered** VAL accuracy compared with the 128×128 baseline B0. Smoothing removes the fur
micro-texture that LBP and GLCM measure (LBP alone 14.9 % → 13.5 % with the Gaussian), and
equalisation and normalisation distort the colour statistics (colour alone 10.6 % → 9.5 % with
per-image normalisation). Only 64×64 beat the baseline, by one image out of 736, which is well inside the ±1.3-point standard error,
so the honest reading is that 64×64 is not worse. It is also 2.6× faster and
47 % smaller, so following the rule fixed before the experiment,
**64x64** was selected.

![1-NN VAL accuracy for each preprocessing change](../results/figures/fig2_preprocessing_val_accuracy.png)

The bar chart shows the same experiments: all bars except R2 (64×64) are below the baseline, and the filters F1 and F2 cost the most
(3.7 % and 4.1 %). The image size has
almost no effect on accuracy, but a large one on the feature count and the extraction time.

### 5.2 Preprocessing examples and histograms
![Every preprocessing operation on three example images](../results/figures/prep_overview.png)

The overview applies each operation to the same three images. The filters blur fur and edges, histogram equalisation and stretching raise the
contrast, and per-image normalisation shifts the overall brightness and colour. These are exactly the cues (fine texture and absolute colour)
that the handcrafted descriptors rely on, which explains the drops in Table 1.1.

![Resizing to 128×128, 96×96 and 64×64 with V-channel histograms](../results/figures/prep_resize.png)

INTER_AREA resizing averages blocks of pixels, so the intensity histogram keeps the same overall shape at all three sizes while the finest
detail disappears at 64×64. Since the distribution of intensities barely changes, the colour features stay the same and accuracy is almost
unchanged (R1, R2 in Table 1.1), while the HOG and LBP grids become smaller.

![Mean filter 3×3: image and V-channel histogram before and after](../results/figures/prep_mean.png)

The 3×3 mean filter replaces every pixel by the average of its neighbourhood. The histogram keeps roughly the same range,
because a small window changes the global intensity distribution very little, but the image loses its fine detail. The loss of local contrast lowered VAL accuracy to
11.8 % (F1).

![Gaussian filter 5×5, σ = 1: image and V-channel histogram before and after](../results/figures/prep_gaussian.png)

The Gaussian filter weights nearby pixels more than distant ones, but with a 5×5 window it smooths more than the 3×3 mean filter. It gives
the lowest accuracy of all experiments (11.4 %, F2), because it removes most of the micro-texture used by LBP and GLCM.

![Median filter 3×3: image and V-channel histogram before and after](../results/figures/prep_median.png)

The median filter removes isolated outliers but keeps edges sharper than linear smoothing, and its histogram stays close to the original.
It is the least harmful filter (13.6 %, F3), but it still removes fine texture and does not help.

![Histogram equalisation of the V channel: image and histogram before and after](../results/figures/prep_hist_eq.png)

Equalisation maps every V value through the cumulative histogram, so the output histogram is spread over the full 0 to 255 range. Dark and
bright images become similar, but noise in flat backgrounds is amplified and the brightness differences between breeds are removed,
giving 13.7 % (C1).

![Contrast stretching (2nd to 98th percentile) of the V channel](../results/figures/prep_stretch.png)

Contrast stretching maps the 2nd and 98th percentiles linearly to 0 and 255. Unlike equalisation it keeps the order and
relative spacing of the intensities and only widens the histogram (the brightest 2 % are clipped at 255), so it changes the image less and costs less accuracy (14.1 %, C2).

![Per-image intensity normalisation (mean 128, std 48 per channel)](../results/figures/prep_per_image.png)

Per-image normalisation moves every image to the same mean and spread, so the histogram is centred at 128. This removes the absolute
brightness and colour of the coat, which is a useful cue for breeds; the colour features suffer most
(colour alone 10.6 % → 9.5 %).

### 5.3 Handcrafted feature visualisations
![Colour histograms of four breeds (Bengal, Ragdoll, chihuahua, boxer)](../results/figures/fig3_color_histograms.png)

The hue histograms separate the breeds visibly, for example the orange-brown boxer and the grey-white Ragdoll. However, the background often
covers a large part of the image and contributes as much to the histogram as the pet, so images of the same breed with different backgrounds
can be further apart than images of different breeds.

![Uniform LBP code maps and histograms of the same four breeds](../results/figures/fig3_lbp_histograms.png)

The LBP code maps show the fur texture as fine patterns, and the histograms are dominated by the same few uniform patterns (flat areas and
straight edges) for all four breeds. They differ mainly in the proportions of these bins, which explains why LBP alone reaches only
6.4 % TEST accuracy.

![GLCM matrices and GLCM statistics of the four breeds](../results/figures/fig3_glcm_statistics.png)

The GLCM of a smooth short coat is concentrated near its diagonal (high homogeneity, low contrast), while long or patterned fur spreads it
out. These differences are real, but within-breed variation from the background and the lighting is of the same size, so GLCM alone gives
5.5 % on TEST.

![Example images with HOG cells, LBP code map and SIFT keypoints](../results/figures/fig7_descriptor_visualisations.png)

HOG captures the outline of the pet and of strong background edges equally, LBP responds to texture everywhere in the image, and SIFT puts
many keypoints on textured background as well as on the face. None of the handcrafted descriptors knows where the pet is, which is the main
reason for their low accuracy compared with the transformer.

![HOG computation steps: grey image, horizontal and vertical gradients, magnitude and orientation](../results/figures/fig7_hog_gradient_steps.png)

The steps show how HOG is built from scratch: the [-1, 0, 1] gradients give the edge magnitude and orientation. Strong gradients lie on the outline of the
pet and on background edges, while the fur gives many weak responses. Each 8×8 cell then collects an orientation histogram weighted by the
magnitude. Block normalisation (L2-Hys) then makes the descriptor robust to lighting changes.

### 5.4 BoVW vocabulary size
| V | VAL 1-NN | k-means fit (s) | Matrix (MB) |
|---|---|---|---|
| 100 | 7.07 % | 24.3 | 2.80 |
| 200 | 6.11 % | 40.1 | 5.61 |
| 500 | 5.98 % | 91.6 | 14.02 |

Table: BoVW vocabulary size on VAL

Larger vocabularies give sparser histograms (about 319 keypoints spread over up to 500 words), so the distances become
noisier. V = 100 is both the most accurate and the cheapest setting.

![BoVW: VAL accuracy and k-means fit time against the vocabulary size](../results/figures/stage4_bovw_vocabulary.png)

Accuracy falls slightly as V grows while the k-means fit time grows roughly linearly with V (24 s to 92 s),
so a larger vocabulary has no benefit here.

### 5.5 Table 1.2: Feature sets
| Feature set | Features | 1-NN VAL | 1-NN TEST | K-NN | K-NN VAL | VAL F1 | K-NN TEST | TEST F1 |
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

Table: Table 1.2, accuracy and macro-F1 of every feature set

The transformer dominates (89.5 % TEST); the best single handcrafted family is HOG (9.3 %).
ALL is worse than the transformer alone because K-NN weighs all 3241 standardised columns equally and
2473 of them are weak. The tuned K-NN improves on 1-NN for
8 of 9 feature sets, most for ALL
(68.2 % → 75.3 %).

![Confusion matrix, Swin-T backbone, K-NN on TEST](../results/figures/fig6_confusion_transformer_test.png)

The matrix has a strong diagonal (89.5 %). The largest confusions (true → predicted, count) are Bengal → Egyptian Mau (25), Ragdoll → Birman (20), Abyssinian → Bengal (20), Russian Blue → British Shorthair (19), american pit bull terrier → staffordshire bull terrier (19).
They are visually similar breeds, and 98 % of all errors stay within the same species (cat or dog), against
55 % if errors were random.

![Confusion matrix, all handcrafted features, K-NN on TEST](../results/figures/fig6_confusion_handcrafted_test.png)

The handcrafted matrix is spread almost uniformly off the diagonal (10.3 % correct). 68 % of the errors
stay within the species, against 55 % by chance, so the features carry some cat-versus-dog information but very little about
the breed: the errors are not concentrated on similar breeds as for the transformer.

![Confusion matrix, BoVW, K-NN on TEST](../results/figures/fig6_confusion_bovw_test.png)

BoVW behaves like the handcrafted features (9.5 % correct, 62 % of the errors within the species against
55 % by chance), with no clear structure in the errors. Local SIFT patterns from the background and the pet are mixed in one histogram, so the classifier mostly guesses.

![Confusion matrix, ALL, K-NN on TEST](../results/figures/fig6_confusion_all_test.png)

ALL keeps the diagonal of the transformer but with more scattered errors (75.3 % correct; largest confusions Siamese → Birman (34), american pit bull terrier → staffordshire bull terrier (28), Ragdoll → Birman (25), British Shorthair → Russian Blue (23), Bengal → Egyptian Mau (20)). The extra
handcrafted and BoVW columns add noise to every distance and move some neighbours to the wrong breed.


![Confusion matrices of the remaining feature sets (colour, LBP, GLCM, HOG, pooled HOG), K-NN on TEST](../results/figures/fig6_confusion_other_test.png)

The single handcrafted families show the same picture as all handcrafted features together: errors spread over all breeds, and only HOG, the strongest family, shows a faint diagonal. Accuracy on TEST and, in brackets, the share of errors that stay within the species are: Colour 5.4 % (58 %); LBP 6.4 % (63 %); GLCM 5.5 % (60 %); HOG 9.3 % (67 %); Pooled HOG 6.0 % (65 %). The chance level for that share is about 55 %, so each family carries a little cat-versus-dog information but almost none about the breed, which matches their 5 to 9 % accuracy in Table 1.2.
### 5.6 Table 1.3: K-NN grid
| Feature set | E3 | E5 | E9 | E15 | C3 | C5 | C9 | C15 | Chosen | TEST acc |
|---|---|---|---|---|---|---|---|---|---|---|
| Colour | 11.82 | 10.87 | 10.60 | 10.46 | 11.82 | 11.41 | **12.09** | 11.96 | K = 9, cosine | 5.40 % |
| LBP | **12.23** | 12.09 | 11.55 | 12.09 | 12.09 | 11.96 | 10.05 | 10.87 | K = 3, euclidean | 6.38 % |
| GLCM | **8.97** | 8.97 | 7.47 | 7.88 | 7.74 | 7.61 | 7.47 | 6.25 | K = 3, euclidean | 5.45 % |
| HOG | 9.92 | 8.97 | 8.02 | 8.29 | 12.36 | 11.96 | 11.41 | **13.04** | K = 15, cosine | 9.27 % |
| Pooled HOG | 8.29 | 8.02 | 6.66 | 8.29 | **9.51** | 8.83 | 7.74 | 7.61 | K = 3, cosine | 6.00 % |
| All handcrafted | 13.45 | 13.32 | 11.82 | 10.73 | 14.67 | 15.08 | 14.95 | **16.30** | K = 15, cosine | 10.30 % |
| Swin-T backbone | 89.81 | 89.67 | 88.99 | 87.64 | **91.30** | 91.03 | 91.17 | 90.76 | K = 3, cosine | 89.48 % |
| BoVW | 7.61 | 7.34 | 7.88 | 8.56 | 8.97 | 9.38 | 9.92 | **12.23** | K = 15, cosine | 9.48 % |
| ALL | 72.96 | 75.27 | 75.14 | 74.73 | 76.49 | **81.39** | 81.11 | 80.71 | K = 5, cosine | 75.31 % |

Table: Table 1.3, VAL accuracy (%) for every K and distance (E = Euclidean, C = cosine; bold = chosen) and TEST accuracy of the chosen setting

Cosine wins for 7 of 9 feature sets. After standardisation, images with strong edges or many keypoints have
longer vectors; cosine compares only the direction of the vector, which suits HOG (edge strength varies with lighting), BoVW (sparse
histograms) and the transformer embedding. LBP and GLCM are low-dimensional and their absolute values are meaningful, so the Euclidean
distance is as good or better there. Strong features prefer a small K (transformer K = 3), weak and noisy ones a larger K
(HOG, BoVW and all handcrafted, K = 15). TEST was evaluated only for the chosen setting.

![VAL accuracy versus K for every feature set (circle = chosen setting)](../results/figures/fig4_val_accuracy_vs_k.png)

For the transformer both curves stay within about two points, so the choice of K hardly matters, and cosine is above
Euclidean for every K. For HOG, BoVW and all handcrafted features the cosine accuracy is highest at K = 15, because averaging more
neighbours reduces the effect of single wrong neighbours; for LBP and GLCM accuracy falls with K, because their nearest neighbour is
already the most informative one.

### 5.7 Why VAL over-estimates handcrafted features
| Feature set | 1-NN VAL | 1-NN TEST | Drop (points) |
|---|---|---|---|
| Colour | 11.7 % | 5.1 % | 6.6 |
| LBP | 12.8 % | 6.1 % | 6.7 |
| GLCM | 9.0 % | 5.5 % | 3.5 |
| HOG | 9.6 % | 6.0 % | 3.6 |
| Pooled HOG | 9.0 % | 5.0 % | 4.0 |
| All handcrafted | 13.7 % | 8.0 % | 5.8 |
| Swin-T backbone | 88.6 % | 87.6 % | 1.0 |
| BoVW | 7.1 % | 6.2 % | 0.8 |
| ALL | 68.1 % | 68.2 % | -0.1 |

Table: 1-NN accuracy on VAL and TEST

The official lists are blocks of consecutive image numbers (for example Abyssinian 1 to 9 in test, 10 to 19 in trainval), and consecutive
numbers often come from the same photo session. Our VAL is a random part of trainval, so many VAL images have a "sibling" (number ±3) in TRAIN,
while TEST images do not. Among the VAL images correctly classified by colour 1-NN, 35 % had a sibling as
nearest neighbour, against 6 % expected by chance. This explains drops such as colour
11.7 % → 5.1 %, while the transformer is stable (88.6 % →
87.6 %). TEST was still never used for a decision.

### 5.8 Table 1.4: Feature selection with mRMR
| k | K-NN | VAL acc | TEST acc | TEST F1 | Selection (s) | #Handcrafted | #Transformer | #BoVW | Chosen |
|---|---|---|---|---|---|---|---|---|---|
| 20 | K=5, cosine | 79.21 % | 78.74 % | 78.16 % | 9.8 | 0 | 20 | 0 |  |
| 50 | K=5, cosine | 86.96 % | 87.24 % | 86.98 % | 17.5 | 0 | 50 | 0 |  |
| 100 | K=5, cosine | 88.59 % | 89.29 % | 89.08 % | 33.7 | 0 | 100 | 0 | ✓ |

Table: Table 1.4, mRMR on ALL with the K-NN setting of ALL from Table 1.3

mRMR selects only transformer columns, because their F-statistics are far higher than those of any handcrafted or BoVW column. Keeping
100 of 3241 columns raises TEST accuracy from 75.3 % (ALL) to 89.3 % and cuts the
prediction time from 0.221 to 0.017 ms per image.

![VAL accuracy versus k for mRMR and selected features per method](../results/figures/fig5_mrmr_val_accuracy.png)

Accuracy still rises at k = 100, so the optimum may lie above the allowed grid; with only 20 columns the selected set already reaches
79.2 % on VAL. The right panel confirms that no handcrafted or BoVW column is selected at any k.

### 5.9 Table 1.5: Cost
| Category | Item | Extraction (ms/img) | Memory (MB) | Selection (s) | Predict (ms/img) |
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

Table: Table 1.5, cost of every method (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, 15.7 GB RAM, GPU: none (CPU only))

Memory is the size of the float32 feature matrices for all 7,349 images (plus the model weights or the vocabulary where relevant; see
`memory_note` in the CSV). All times are measured. Swin-T extraction (44 ms per image on 4 CPU cores) is about
7× slower than all handcrafted descriptors together, but its 768-D vectors make
prediction faster than the 2373-D handcrafted vectors.

![Feature extraction time per image for every method](../results/figures/cost_extraction_time.png)

On the logarithmic scale the transformer is the most expensive extractor, followed by BoVW (SIFT detection dominates its
13 ms per image). Among the handcrafted descriptors colour and GLCM are the slowest, and HOG is the fastest despite
having the most features.

## 6 Discussion
**What worked.** The frozen transformer (89.5 % on TEST without any training); the cosine distance for
high-dimensional or histogram features; mRMR to remove the weak columns from ALL; a tuned K instead of 1-NN for noisy features.

**What did not work, and why.** Every smoothing, contrast and normalisation step, because they remove the texture and colour cues the
descriptors rely on; larger BoVW vocabularies, because the histograms become sparse; and naive concatenation (ALL), because K-NN gives every
column the same weight.

**Accuracy versus cost.** Handcrafted features are cheap (6.6 ms per image) but about 9× less
accurate. The transformer costs 44 ms per image and 109 MB of weights and is the clear winner;
mRMR-100 reaches the transformer's accuracy with only 100 columns and the fastest prediction.

**Limitations.** VAL is optimistic for low-level features (Section 5.7); 736 VAL images give a standard error of about
±1.3 points, so small differences between settings are not significant; the descriptor tuning was a coordinate search, not a full grid; the
backbone choice is based on published numbers, not on VAL; and the times were measured on a 4-core cloud CPU, not on the team's laptops.

## 7 Individual Contributions
<div class="contrib" markdown="1">

| Member | ID | Contribution |
|---|---|---|
| Ahmed Khaled Mohamed Abdellfattah | 23P0364 | <b>Work</b><ul><li>Dataset and stratified splits</li><li>1-NN and K-NN (Euclidean and cosine distances, standardisation)</li><li>Accuracy, macro-F1 and confusion matrices</li><li>Final results and cost analysis</li><li>Tables 1.2, 1.3 and 1.5</li></ul><b>Notebooks</b><ul><li><code>notebooks/01_dataset_exploration.ipynb</code></li><li><code>notebooks/07_classification.ipynb</code></li><li><code>notebooks/08_final_results.ipynb</code></li><li><code>notebooks/demo_reproduce_table_1_3.ipynb</code></li></ul><b>Code</b><ul><li><code>src/data/dataset.py</code></li><li><code>src/data/splitting.py</code></li><li><code>src/data/download_data.py</code></li><li><code>src/classification/knn.py</code></li><li><code>src/classification/distances.py</code></li><li><code>src/classification/scaling.py</code></li><li><code>src/classification/evaluation.py</code></li><li><code>src/analysis/cost_analysis.py</code></li><li><code>src/analysis/analysis_val_test_gap.py</code></li><li><code>src/stages/stage0_data.py</code></li><li><code>src/stages/stage8_10_classification.py</code></li><li><code>src/main.py</code></li><li><code>src/config.py</code></li></ul><b>Tests</b><ul><li><code>tests/test_dataset.py</code></li><li><code>tests/test_knn.py</code></li><li><code>tests/test_distances.py</code></li></ul> |
| Mohamed Ashraf Salem | 23P0377 | <b>Work</b><ul><li>SIFT bag of visual words and vocabulary-size search</li><li>Feature matrices and feature dictionary</li></ul><b>Notebooks</b><ul><li><code>notebooks/05_bovw.ipynb</code></li></ul><b>Code</b><ul><li><code>src/features/bovw.py</code></li><li><code>src/features/feature_builder.py</code></li><li><code>src/features/feature_dictionary.py</code></li><li><code>src/stages/stage4_bovw.py</code></li><li><code>src/stages/stage5_6_matrices.py</code></li></ul><b>Tests</b><ul><li><code>tests/test_bovw.py</code></li><li><code>tests/test_matrices.py</code></li></ul> |
| Omar Kashef | 23P0298 | <b>Work</b><ul><li>GLCM texture features</li><li>Frozen Swin-T feature extraction</li></ul><b>Notebooks</b><ul><li><code>notebooks/04_transformer.ipynb</code></li></ul><b>Code</b><ul><li><code>src/features/handcrafted/glcm.py</code></li><li><code>src/features/transformer.py</code></li><li><code>src/stages/stage3_transformer.py</code></li></ul><b>Tests</b><ul><li><code>tests/test_glcm.py</code></li></ul> |
| Tervina Samir | 23P0363 | <b>Work</b><ul><li>Preprocessing from scratch</li><li>Colour, LBP, HOG and pooled HOG descriptors and their parameter search on VAL</li><li>mRMR feature selection</li><li>Tables 1.1 and 1.4</li></ul><b>Notebooks</b><ul><li><code>notebooks/02_preprocessing.ipynb</code></li><li><code>notebooks/03_handcrafted_features.ipynb</code></li><li><code>notebooks/06_mrmr.ipynb</code></li></ul><b>Code</b><ul><li><code>src/preprocessing/preprocessing.py</code></li><li><code>src/features/handcrafted/color_features.py</code></li><li><code>src/features/handcrafted/lbp.py</code></li><li><code>src/features/handcrafted/hog.py</code></li><li><code>src/features/handcrafted/pooled_hog.py</code></li><li><code>src/selection/feature_selection.py</code></li><li><code>src/stages/stage1_preprocessing.py</code></li><li><code>src/stages/stage2_handcrafted.py</code></li><li><code>src/stages/stage7_mrmr.py</code></li><li><code>src/stages/stage11_mrmr_eval.py</code></li></ul><b>Tests</b><ul><li><code>tests/test_preprocessing.py</code></li><li><code>tests/test_color.py</code></li><li><code>tests/test_lbp.py</code></li><li><code>tests/test_hog.py</code></li></ul> |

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
