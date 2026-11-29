# اختيار كل parameter وليه (Parameter justifications)

**E** = اختيار **تجريبي** (اتجرّب على VAL واتاخد الأحسن). **D** = **engineering default** (اختيار بالمنطق ومتجرّبش). مكتوب جنب كل parameter هو أنهي نوع. القيم النهائية محفوظة في `config/*.json`، وأي مرحلة بتختار قيمة بتكتبها هناك أوتوماتيك.

## Dataset (`config/dataset_config.json`)
| Parameter | القيمة | النوع | ليه |
|---|---|---|---|
| `RANDOM_SEED` | 42 | D | أي رقم ثابت بيخلي التشغيل يتكرر بنفس النتيجة. الـ seed مش hyper-parameter ومينفعش نعمله tuning. |
| `VAL_RATIO` | 0.2 | D | حوالي 80 TRAIN و20 VAL لكل breed. لو 0.1 يبقى 10 صور VAL بس للـ breed فالقياس noisy، ولو 0.3 بنقلل جيران الـ K-NN. |

## Preprocessing (`config/preprocessing_config.json`)
| Parameter | القيمة | النوع | ليه |
|---|---|---|---|
| `MEAN_KERNEL_SIZE` | 3 | D | أصغر kernel بيشيل الـ noise. الـ 5×5 بيمسح الـ texture عند 128px. |
| `GAUSSIAN_KERNEL_SIZE`, `GAUSSIAN_SIGMA` | 5، 1.0 | D | الـ kernel لازم يغطي ±2σ (5 = 2·2+1)، وσ=1 قوته قريبة من الـ mean 3×3 عشان المقارنة تبقى عادلة. |
| `MEDIAN_KERNEL_SIZE` | 3 | D | بيشيل البكسلات الشاذة وبيحافظ على الحواف والخطوط الرفيعة. |
| Stretch percentiles | 2 / 98 | D | بنتجاهل 2% من كل طرف. لو 0/100 مش هيحصل stretching في أغلب الصور. |
| `NORM_TARGET_MEAN/STD` | 128 / 48 | D | بيرجّع الصورة لـ 8-bit (±2.66σ جوه 0..255). |
| Resize | **64** | **E** | اتقارن 128 و96 و64 (Table 1.1). |
| Filter / contrast / normalisation | **none** | **E** | كلهم قللوا الـ VAL accuracy (Table 1.1). |

## Handcrafted (`config/feature_config.json`) — كلها اتعملها coordinate search على VAL (1-NN، الـ family لوحدها)، الجدول في `results/tables/stage2_descriptor_tuning.csv`
| Parameter | المتجرّب | المختار | النوع | ليه |
|---|---|---|---|---|
| `RGB_HIST_BINS` | 8 / 16 / 32 | 16 | E | الـ 8 خشن زيادة، والـ 32 noisy مع 4,096 بكسل. |
| `HUE_HIST_BINS` | 12 / 18 / 36 | 18 | E | 20° لكل bin. |
| `LBP_NEIGHBORS`, `LBP_RADIUS` | (8,1) (8,2) (16,2) | 8، 1 | E | P=16 بيدّي 243 bin، والـ histograms فاضية عند 64px. |
| `LBP_GRID` | 2×2 / 3×3 / 4×4 | 2×2 | E | الخلايا الكبيرة histograms بتاعتها مستقرة أكتر. |
| `GLCM_GRAY_LEVELS` | 16 / 32 / 64 | 64 | E | — |
| `GLCM_DISTANCES` | [1] / [1,2,4] / [1,2,4,8] | [1,2,4,8] | E | المسافات الكبيرة بتلقط texture الفرو الخشن. |
| `GLCM_ANGLES` | 0/45/90/135 | 0/45/90/135 | D | الـ GLCM symmetric، فالـ 4 دول بيغطوا كل الاتجاهات. |
| `HOG_CELL_SIZE` | 8 / 16 / 32 | 8 | E | عند 64px بيدّي 8×8 cells. |
| `HOG_ORIENTATION_BINS` | 6 / 9 / 12 | 9 | E | 20° لكل bin (Dalal & Triggs). |
| `HOG_BLOCK_SIZE` | — | 2 | D | القيمة القياسية: block 2×2 بيتحرك cell واحدة. |
| `HOG_POOLING_GRID` | 2 / 3 / 4 | 4 | E | 144 feature. |
| `HOG_POOLING_METHOD` | — | mean | D | الـ mean أهدى في الـ noise من الـ max. |

## Transformer (`config/transformer_config.json`)
| Parameter | القيمة | النوع | ليه |
|---|---|---|---|
| `TRANSFORMER_BACKBONE` | swin_tiny_patch4_window7_224 | D | أعلى ImageNet accuracy بأقل تكلفة على CPU بين الاقتراحات الثلاثة (أرقام منشورة، مش تجربة VAL). |
| `PRETRAINED_WEIGHTS` | Microsoft ImageNet-1k (= timm `.ms_in1k`) | D | الـ weights الرسمية. |
| `FEATURE_LAYER` | global avg pool بعد آخر LayerNorm | D | ده الـ input الطبيعي لأي classification head، يعني vector واحد للصورة. |
| `BATCH_SIZE` | 32 | D | مبيأثرش على النتيجة. بيتحكم في السرعة والذاكرة بس. |

## BoVW (`config/bovw_config.json`)
| Parameter | القيمة | النوع | ليه |
|---|---|---|---|
| `SIFT_IMAGE_SIZE` | 224 | D | الدكتور سامح بالأصلي أو بـ 224. الحجم الثابت بيخلي عدد الـ keypoints متقارب. |
| `MAX_DESCRIPTORS_PER_IMAGE` | 200 | (الدكتور) | محدد في ملف المشروع. |
| `VOCABULARY_SIZE` | **100** من {100, 200, 500} | **E** | أعلى VAL 1-NN وأرخص حاجة. |
| `KMEANS_RANDOM_SEED`, `n_init`, `max_iter` | 42، 1، 100 | D | تكرار النتيجة. وn_init=1 عشان الوقت. |

## Classifier و mRMR (`config/experiment_config.json`)
| Parameter | القيمة | النوع |
|---|---|---|
| K، distance | لكل feature set، من {3,5,9,15} × {euclidean, cosine} | E (Table 1.3) |
| mRMR k | **100** من {20, 50, 100} | E (Table 1.4) |
| Tie-break في الـ grid | K الأصغر، وبعدين euclidean | D |
