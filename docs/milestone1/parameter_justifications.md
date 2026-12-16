# Parameter justifications

**E** = **empirical** choice (tried on VAL, best one kept). **D** = **engineering default** (chosen by reasoning, not tuned). Each parameter is marked with its type. The final values are stored in `config/milestone1/*.json`, and any stage that chooses a value writes it there automatically.

## Dataset (`config/milestone1/dataset_config.json`)
| Parameter | Value | Type | Why |
|---|---|---|---|
| `RANDOM_SEED` | 42 | D | Any fixed number makes the run repeatable with the same result. The seed is not a hyper-parameter and must not be tuned. |
| `VAL_RATIO` | 0.2 | D | About 80 TRAIN and 20 VAL images per breed. With 0.1 a breed would have only 10 VAL images, so the measurement is noisy; with 0.3 the K-NN has fewer neighbours to use. |

## Preprocessing (`config/milestone1/preprocessing_config.json`)
| Parameter | Value | Type | Why |
|---|---|---|---|
| `MEAN_KERNEL_SIZE` | 3 | D | The smallest kernel that removes noise. A 5×5 kernel wipes out the texture at 128px. |
| `GAUSSIAN_KERNEL_SIZE`, `GAUSSIAN_SIGMA` | 5, 1.0 | D | The kernel must cover ±2σ (5 = 2·2+1), and σ=1 has a strength close to the 3×3 mean filter, so the comparison is fair. |
| `MEDIAN_KERNEL_SIZE` | 3 | D | Removes outlier pixels while keeping edges and thin lines. |
| Stretch percentiles | 2 / 98 | D | Ignores 2% at each end. With 0/100 most images would not be stretched at all. |
| `NORM_TARGET_MEAN/STD` | 128 / 48 | D | Brings the image back to 8-bit (±2.66σ fits inside 0..255). |
| Resize | **64** | **E** | 128, 96 and 64 were compared (Table 1.1). |
| Filter / contrast / normalisation | **none** | **E** | All of them lowered the VAL accuracy (Table 1.1). |

## Handcrafted (`config/milestone1/feature_config.json`) — all tuned by coordinate search on VAL (1-NN, each family on its own); the table is in `results/milestone1/tables/stage2_descriptor_tuning.csv`
| Parameter | Tried | Chosen | Type | Why |
|---|---|---|---|---|
| `RGB_HIST_BINS` | 8 / 16 / 32 | 16 | E | 8 is too coarse, and 32 is noisy with only 4,096 pixels. |
| `HUE_HIST_BINS` | 12 / 18 / 36 | 18 | E | 20° per bin. |
| `LBP_NEIGHBORS`, `LBP_RADIUS` | (8,1) (8,2) (16,2) | 8, 1 | E | P=16 gives 243 bins, and the histograms are mostly empty at 64px. |
| `LBP_GRID` | 2×2 / 3×3 / 4×4 | 2×2 | E | Larger cells give more stable histograms. |
| `GLCM_GRAY_LEVELS` | 16 / 32 / 64 | 64 | E | — |
| `GLCM_DISTANCES` | [1] / [1,2,4] / [1,2,4,8] | [1,2,4,8] | E | Larger distances capture the coarse fur texture. |
| `GLCM_ANGLES` | 0/45/90/135 | 0/45/90/135 | D | The GLCM is symmetric, so these 4 angles cover all directions. |
| `HOG_CELL_SIZE` | 8 / 16 / 32 | 8 | E | At 64px this gives 8×8 cells. |
| `HOG_ORIENTATION_BINS` | 6 / 9 / 12 | 9 | E | 20° per bin (Dalal & Triggs). |
| `HOG_BLOCK_SIZE` | — | 2 | D | The standard value: a 2×2 block that moves by one cell. |
| `HOG_POOLING_GRID` | 2 / 3 / 4 | 4 | E | 144 features. |
| `HOG_POOLING_METHOD` | — | mean | D | The mean is less sensitive to noise than the max. |

## Transformer (`config/milestone1/transformer_config.json`)
| Parameter | Value | Type | Why |
|---|---|---|---|
| `TRANSFORMER_BACKBONE` | swin_tiny_patch4_window7_224 | D | Highest ImageNet accuracy for the lowest CPU cost among the three suggested models (published numbers, not a VAL experiment). |
| `PRETRAINED_WEIGHTS` | Microsoft ImageNet-1k (= timm `.ms_in1k`) | D | The official weights. |
| `FEATURE_LAYER` | global average pool after the last LayerNorm | D | This is the natural input of any classification head, i.e. one vector per image. |
| `BATCH_SIZE` | 32 | D | Does not affect the result; it only controls speed and memory. |

## BoVW (`config/milestone1/bovw_config.json`)
| Parameter | Value | Type | Why |
|---|---|---|---|
| `SIFT_IMAGE_SIZE` | 224 | D | The professor allows the original size or 224. A fixed size keeps the number of keypoints similar across images. |
| `MAX_DESCRIPTORS_PER_IMAGE` | 200 | (spec) | Set in the project description. |
| `VOCABULARY_SIZE` | **100** from {100, 200, 500} | **E** | Highest VAL 1-NN accuracy and the cheapest option. |
| `KMEANS_RANDOM_SEED`, `n_init`, `max_iter` | 42, 1, 100 | D | Repeatable results; n_init=1 to save time. |

## Classifier and mRMR (`config/milestone1/experiment_config.json`)
| Parameter | Value | Type |
|---|---|---|
| K, distance | per feature set, from {3,5,9,15} × {euclidean, cosine} | E (Table 1.3) |
| mRMR k | **100** from {20, 50, 100} | E (Table 1.4) |
| Tie-break in the grid | smaller K first, then euclidean | D |
