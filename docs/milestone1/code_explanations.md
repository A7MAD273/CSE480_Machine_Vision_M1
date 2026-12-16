# Code explanations

This file explains every file in `src/` in the order the project runs. Each part covers: what the function does, its inputs and outputs, the mathematical idea, common mistakes, and how it hands over to the next stage.

> Matrix convention for the whole project:
> **row = image**, **column = feature**. The labels are a separate array in the same row order.
> Adding a feature = adding a column. Adding an image = adding a row. Feature selection = removing columns. Standardisation = changing the values only, the shape stays the same. Predictions = a separate vector.

---

## 0. `config.py` — one place for paths and parameters
- `load(name)`: reads `config/milestone1/<name>_config.json`. It has a cache that is refreshed when the file changes (the descriptors call it for every image).
- `update_config(name, **values)`: stages that **choose** a value on VAL (such as the preprocessing or the vocabulary size) write it here, and later stages read it from the same place. So each value is written in one place only.
- `dataset_path()`: where the dataset is. It can be changed with the environment variable `PETS_DIR`.

## 1. `dataset.py` — Stage 0
- `read_annotation_list(path, split)`: reads the lines of `trainval.txt` and `test.txt`. Each line: `image_name class_id species breed_id`. class_id goes from 1 to 37, so we subtract 1 to get labels 0 to 36.
- `build_index()`: builds one table for all 7,349 images, and every image gets a fixed `image_id` (0 to 7348). **This image_id is the row identity in every feature matrix.**
- `load_rgb(path)`: opens any image and converts it to RGB uint8. The dataset has 3 RGBA images, and this conversion handles them.
- `validate(df)`: checks that there are 7,349 images, 37 breeds, no duplicate names, and that every image opens. **No image is dropped silently**: an image that cannot be opened shows up in the report.
- `resized_cache(df, size)`: resizes all images once to 128, 96, 64 and 224 and saves them in `data/cache/`, so the experiments do not decode the JPEGs every time. Resizing uses `cv2.resize(INTER_AREA)`; the professor allows a library for resizing.

## 2. `splitting.py` — Stage 0
- `stratified_split(labels, val_ratio, seed)`: inside **each breed separately**, shuffle with the seed and send `round(0.2 × n)` images to VAL and the rest to TRAIN.
  - **Why stratified?** If we drew 20% at random from everything, one breed might get 12 VAL images and another 28, so the VAL accuracy would depend on luck, not on the quality of the features.
- `make_splits()`: saves `data/splits/{train,val,test}_indices.npy` **only once**, and does not overwrite them unless `force=True`.
- `check_no_overlap()`: checks that no image is in more than one split.
- **Common mistake:** making a new split for every experiment. Then the results are not comparable.

## 3. `preprocessing.py` — Stage 1 (all from scratch)
| function | Mathematical idea |
|---|---|
| `convolve2d(img, kernel)` | `out[y,x] = Σ kernel[i,j]·img[y+i−r, x+j−r]`. `sliding_window_view` gives a view of all k×k windows and `einsum` multiplies them by the kernel, so there is no loop over pixels. Borders use reflect padding. |
| `mean_kernel(k)` | All weights are `1/k²`, i.e. the average of the neighbours. |
| `gaussian_kernel(k, σ)` | `G = exp(−(x²+y²)/(2σ²))`, then divided by its sum so the weights sum to 1. |
| `median_filter` | The median of each window. **Non-linear**: one noisy pixel does not move the median, so edges stay sharp. |
| `histogram256` | `h[v]` = number of pixels with value v. |
| `equalize_channel` | `T(v) = round((cdf(v) − cdf_min)/(N − cdf_min)·255)`, so the output histogram is approximately flat. |
| `stretch_channel` | `T(v) = (v − a)/(b − a)·255`, where a and b are the 2nd and 98th percentiles. It keeps the **shape** of the histogram and only stretches it. |
| `intensity_normalize` | `z = (x − μ)/σ` per channel, then `x' = 128 + 48·z`. All images get the same mean and spread. |
- Equalisation and stretching work on the **V channel of HSV only**. If they worked on R, G and B separately, the colours would change and a cat's fur would get the wrong colour.
- `apply_pipeline(rgb, cfg)`: the order is fixed: resize → filter → contrast → normalisation.

## 4. Descriptors — Stage 2 (each one is a function that takes an image and returns a 1-D vector)
### `color_features.py` (Family A)
- `moments(x)`: mean, std, skewness `E[(x−μ)³]/σ³` and excess kurtosis `E[(x−μ)⁴]/σ⁴ − 3`. If σ=0 we return 0 instead of dividing by zero.
- `color_features(rgb)`: 6 channels (R G B H S V) × 4 statistics = 24, RGB histograms (3×16 = 48), and a hue histogram (18). Total 90.

### `lbp.py` (Family B1)
- `uniform_lut(P)`: a table that maps the raw code (0 to 2^P−1) to a bin number. A pattern is uniform if it has ≤ 2 circular transitions. For P=8 there are 58 uniform patterns + one bin for the rest = 59.
- `lbp_codes(gray)`: for each of the P neighbours on a circle of radius R, read the value with bilinear interpolation, compare with the centre `s(g_p − g_c)`, and build the code `Σ s·2^p`. The loop is over the P neighbours, not over the pixels.
- `lbp_features(rgb)`: a histogram of the whole image + a histogram for each grid cell. Each histogram sums to 1.

### `glcm.py` (Family B2)
- `quantize(gray, L)`: `q = floor(g·L/256)`.
- `glcm(q, dy, dx, L)`: counts the pairs `(q[y,x], q[y+dy,x+dx])` with bincount, then adds `C + Cᵀ` (symmetric) and normalises.
- `glcm_stats(P)`: contrast, homogeneity, energy (ASM), correlation and entropy. The formulas are at the top of the file.

### `hog.py` and `pooled_hog.py` (Family C)
- `gradients`: `Gx = I(x+1) − I(x−1)` and `Gy = I(y+1) − I(y−1)`, plus magnitude and orientation (unsigned, 0 to 180).
- `cell_histograms`: each pixel gives its magnitude to the 2 nearest orientation bins with linear interpolation. All votes are counted with `bincount`.
- `block_tensor` and `l2_hys`: blocks of 2×2 cells that move by one cell. Normalisation: `v/√(‖v‖²+ε²)`, then clip at 0.2, then normalise again.
- `pooled_hog_features`: average the cells inside each block, then mean pooling over a 4×4 grid, then L2. The result has 144 numbers instead of 1764.
- `hog_visual`: a picture of the cell histograms, for the figures.

## 5. `feature_builder.py`
- `extract_handcrafted(cache, rows, prep)`: runs the five families on all images in parallel (4 processes), and measures the time of each family per image with `time.perf_counter`.
- `save_matrix / load_matrix`: each matrix is saved in `features/milestone1/<group>/<name>_<split>_X.npy`. The ids and labels of each split are in `features/milestone1/image_ids/` and `features/milestone1/labels/`.
- `concat_checked(blocks, ids_list)`: **horizontal concatenation = adding columns**. It refuses to continue if the order of the image ids differs between blocks.
- `validate_matrix`: checks the number of rows, that the ids match the split, that there is no NaN or Inf, and that the labels are in the right range.

## 6. `transformer.py` — Stage 3
- `build_model()`: builds Swin-Tiny from timm and loads Microsoft's official weights (ImageNet-1k) with `weights_only=True`, then `reset_classifier(0)` to remove the head. The model is in `eval()` and every `requires_grad=False`, **i.e. frozen**.
- `normalise_batch`: divides by 255, then `(x − mean)/std` with the ImageNet numbers.
- `extract`: batches of 32 images under `torch.no_grad()`; the output is one 768-D vector per image.

## 7. `bovw.py` — Stage 4
- `extract_all_sift`: OpenCV SIFT on 224 grayscale images. Each keypoint has a descriptor of 128 numbers. **This matrix has one row per keypoint, not per image.**
- `vocabulary_sample`: ≤ 200 random descriptors from each **TRAIN image only**.
- `fit_vocabulary`: k-means (a library is allowed); the result is a V×128 vocabulary.
- `encode`: each descriptor goes to its nearest word (our Euclidean distance), then a histogram per image and L1-normalisation. **This is the BoVW matrix: one row per image and one column per word.**

## 8. `feature_dictionary.py` — Stage 6
- `build()`: one entry per column of X_ALL with: index, name, method, family, computation, preprocessing, resolution, matrix and index_in_matrix.
- `validate()`: checks that the number of columns in each `.npy` file equals the dictionary, and that each block of ALL is exactly equal to its own matrix.

## 9. `feature_selection.py` — Stage 7 (mRMR with a library)
- `mrmr_select`: `mrmr_classif` from the `mrmr_selection` library. Relevance = F-statistic, redundancy = |Pearson correlation|, combined as a **ratio**: `F(f) / mean|corr(f, selected)|`. The selection is greedy and fitted on TRAIN only. The output is **indices** that we apply to VAL and TEST, and we use the **original values** of the selected columns.

## 10. `scaling.py` — Stage 8
- `Standardizer.fit(X_train)`: mean and std of each column from TRAIN only. If std = 0 we set it to 1 (a constant column becomes all zeros after scaling).
- `transform(X)`: `(X − mean_TRAIN)/std_TRAIN`. **The same numbers are applied to VAL and TEST.**

## 11. `distances.py` and `knn.py` — Stages 9–10
- `euclidean(Q, T)`: `√(‖q‖² + ‖t‖² − 2 q·t)` with one matrix product, no loop over pairs.
- `cosine(Q, T)`: `1 − q·t/(‖q‖‖t‖)`.
- `KNN.neighbours`: loops over batches of queries (this is allowed); in each batch: distance matrix → `argpartition` → sort.
- `KNN.vote`: counts the votes (uniform). On a **tie** we walk through the neighbours from nearest to farthest and take the first one whose class is among the tied classes.
- 1-NN = KNN with K=1 and Euclidean.

## 12. `evaluation.py`
- accuracy, confusion matrix `C[true, pred]`, and macro-F1 (the mean F1 over the 37 breeds; every breed has the same weight).

## 13. Stage files
| File | Stage | Outputs |
|---|---|---|
| `stage0_data.py` | Data and splits | `data/splits/*.npy`, `dataset_index.csv` and the breed distribution |
| `stage1_preprocessing.py` | Preprocessing study | `table_1_1_preprocessing.csv` and `preprocessing_config.json → SELECTED` |
| `stage2_handcrafted.py` | Tuning + extraction | `stage2_descriptor_tuning.csv` and `features/milestone1/handcrafted/*` |
| `stage3_transformer.py` | Swin-T | `features/milestone1/transformer/*` and `transformer_meta.json` |
| `stage4_bovw.py` | BoVW | `features/milestone1/bovw/*`, `features/milestone1/vocabularies/*` and `stage4_bovw_vocabulary.csv` |
| `stage5_6_matrices.py` | ALL + dictionary | `features/milestone1/all/*` and `feature_dictionary.json` |
| `stage7_mrmr.py` | mRMR | `features/milestone1/mrmr/*` and `mrmr_selection.json` |
| `stage8_10_classification.py` | 1-NN + grid | `table_1_2`, `table_1_3`, `predictions` and `confusion matrices` |
| `stage11_mrmr_eval.py` | mRMR evaluation | `table_1_4` |
| `cost_analysis.py` | Cost | `table_1_5` |
| `visualization.py` | Figures | `results/milestone1/figures/*.png` |
| `build_outputs.py` | Dashboard, docs and report | `dashboard/`, `docs/milestone1/*.md` and `report/*` |
| `main.py` | Runs everything | — |
