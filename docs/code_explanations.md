# شرح الكود بالترتيب (Code explanations)

الملف ده بيشرح كل ملف في `src/` بنفس ترتيب تشغيل المشروع. كل جزء فيه: الـ function بتعمل إيه، الـ inputs والـ outputs، الفكرة الرياضية، أخطاء شائعة، وإزاي بتسلّم للمرحلة اللي بعدها.

> قاعدة المصفوفات (Matrix convention) في المشروع كله:
> **الصف (row) = صورة**، **العمود (column) = feature**. الـ labels في array لوحدها بنفس ترتيب الصفوف.
> إضافة feature = إضافة عمود. إضافة صورة = إضافة صف. feature selection = حذف أعمدة. standardisation = تغيير القيم بس من غير ما الأبعاد تتغير. الـ predictions = vector منفصل.

---

## 0. `config.py` — مكان واحد للـ paths والـ parameters
- `load(name)`: بيقرا `config/<name>_config.json`. فيه cache بيتجدد لو الملف اتغير (لأن الـ descriptors بتنادي عليه لكل صورة).
- `update_config(name, **values)`: المراحل اللي **بتختار** قيمة على VAL (زي الـ preprocessing أو حجم الـ vocabulary) بتكتبها هنا، والمراحل اللي بعدها بتقراها من نفس المكان. كده القيمة مكتوبة في مكان واحد بس.
- `dataset_path()`: مكان الداتا. ممكن تغيّره بالـ environment variable اسمه `PETS_DIR`.

## 1. `dataset.py` — Stage 0
- `read_annotation_list(path, split)`: بيقرا سطور `trainval.txt` و`test.txt`. كل سطر: `اسم_الصورة class_id species breed_id`. الـ class_id من 1 لـ 37، فبنطرح 1 عشان الـ label يبقى من 0 لـ 36.
- `build_index()`: بيعمل جدول واحد لكل الـ 7,349 صورة، وكل صورة ليها `image_id` ثابت (من 0 لـ 7348). **الـ image_id ده هو هوية الصف في كل feature matrix.**
- `load_rgb(path)`: بيفتح أي صورة ويحوّلها RGB uint8. في الداتا 3 صور RGBA، والتحويل ده بيحل المشكلة.
- `validate(df)`: بيتأكد إن العدد 7,349، وإن فيه 37 breed، وإن مفيش أسماء متكررة، وإن كل الصور بتتفتح. **مفيش صورة بتتشال في السكوت**: لو صورة مش بتتفتح بتظهر في التقرير.
- `resized_cache(df, size)`: بيصغّر كل الصور مرة واحدة لـ 128 و96 و64 و224 ويحفظها في `data/cache/`. ده عشان التجارب متفكّش الـ JPEG كل مرة. الـ resizing بـ `cv2.resize(INTER_AREA)`، والدكتور سامح بمكتبة للـ resizing.

## 2. `splitting.py` — Stage 0
- `stratified_split(labels, val_ratio, seed)`: جوه **كل breed لوحده** بنعمل shuffle بالـ seed، وبنبعت `round(0.2 × n)` صورة لـ VAL والباقي لـ TRAIN.
  - **ليه stratified؟** لو سحبنا 20% عشوائي من الكل، ممكن breed يطلعله 12 صورة في VAL وbreed تاني 28، فالـ VAL accuracy هتتأثر بالحظ مش بجودة الـ features.
- `make_splits()`: بيحفظ `data/splits/{train,val,test}_indices.npy` **مرة واحدة بس**، ومبيكتبش فوقهم غير لو اديته `force=True`.
- `check_no_overlap()`: بيتأكد إن مفيش صورة في أكتر من split.
- **خطأ شائع:** إنك تعمل split جديد في كل تجربة. ساعتها النتايج مش هتبقى قابلة للمقارنة.

## 3. `preprocessing.py` — Stage 1 (كله from scratch)
| function | الفكرة الرياضية |
|---|---|
| `convolve2d(img, kernel)` | `out[y,x] = Σ kernel[i,j]·img[y+i−r, x+j−r]`. بنعمل view لكل النوافذ k×k بـ `sliding_window_view` ونضرب في الـ kernel بـ `einsum`، فمفيش loop على البكسلات. الحواف بـ reflect padding. |
| `mean_kernel(k)` | كل الأوزان `1/k²`، يعني متوسط الجيران. |
| `gaussian_kernel(k, σ)` | `G = exp(−(x²+y²)/(2σ²))` وبعدين بنقسم على المجموع عشان المجموع يبقى 1. |
| `median_filter` | median لكل نافذة. **non-linear**: بكسل noise واحد مبيحرّكش الـ median، فالحواف بتفضل حادة. |
| `histogram256` | `h[v]` = عدد البكسلات اللي قيمتها v. |
| `equalize_channel` | `T(v) = round((cdf(v) − cdf_min)/(N − cdf_min)·255)`، فالـ histogram الناتج بيبقى تقريباً flat. |
| `stretch_channel` | `T(v) = (v − a)/(b − a)·255`، وa وb هما الـ percentile 2 و98. بيحافظ على **شكل** الـ histogram وبيمطّه بس. |
| `intensity_normalize` | `z = (x − μ)/σ` لكل channel، وبعدين `x' = 128 + 48·z`. كل الصور تبقى بنفس المتوسط ونفس الـ spread. |
- الـ equalisation والـ stretching بيشتغلوا على **V channel بتاع HSV بس**. لو اشتغلوا على R وG وB كل واحد لوحده، الألوان هتتغير وفرو القطة هيطلع بلون غلط.
- `apply_pipeline(rgb, cfg)`: الترتيب ثابت: resize ← filter ← contrast ← normalisation.

## 4. Descriptors — Stage 2 (كل واحد function بتاخد صورة وترجّع vector 1-D)
### `color_features.py` (Family A)
- `moments(x)`: mean وstd وskewness `E[(x−μ)³]/σ³` وexcess kurtosis `E[(x−μ)⁴]/σ⁴ − 3`. لو σ=0 بنرجّع 0 بدل ما نقسم على صفر.
- `color_features(rgb)`: فيه 6 channels (R G B H S V) × 4 statistics = 24، وRGB histograms (3×16 = 48)، وhue histogram (18). المجموع 90.

### `lbp.py` (Family B1)
- `uniform_lut(P)`: جدول بيحوّل الكود الخام (من 0 لـ 2^P−1) لرقم bin. الـ pattern يبقى uniform لو فيه ≤ 2 transitions دايرية. لـ P=8 فيه 58 uniform + bin واحد للباقي = 59.
- `lbp_codes(gray)`: لكل واحد من الـ P جيران على دايرة نصف قطرها R، بنقرا القيمة بـ bilinear interpolation وبنقارن بالمركز `s(g_p − g_c)`، وبنبني الكود `Σ s·2^p`. الـ loop على الـ P جيران، مش على البكسلات.
- `lbp_features(rgb)`: histogram للصورة كلها + histogram لكل خلية في الـ grid. كل histogram مجموعه 1.

### `glcm.py` (Family B2)
- `quantize(gray, L)`: `q = floor(g·L/256)`.
- `glcm(q, dy, dx, L)`: بيعدّ الأزواج `(q[y,x], q[y+dy,x+dx])` بـ bincount، وبعدين بيجمع `C + Cᵀ` (symmetric) وبيعمل normalize.
- `glcm_stats(P)`: contrast وhomogeneity وenergy (ASM) وcorrelation وentropy. المعادلات مكتوبة في أول الملف.

### `hog.py` و `pooled_hog.py` (Family C)
- `gradients`: `Gx = I(x+1) − I(x−1)` و`Gy = I(y+1) − I(y−1)`، والـ magnitude والـ orientation (unsigned، من 0 لـ 180).
- `cell_histograms`: كل بكسل بيدّي magnitude بتاعه لأقرب 2 orientation bins بـ linear interpolation. كل التصويت بيتعمل بـ `bincount` واحد.
- `block_tensor` و`l2_hys`: blocks من 2×2 cells بتتحرك cell واحدة كل مرة. الـ normalisation: `v/√(‖v‖²+ε²)`، وبعدين clip عند 0.2، وبعدين normalize تاني.
- `pooled_hog_features`: بناخد متوسط الـ cells جوه كل block، وبعدين mean pooling على grid 4×4، وبعدين L2. الناتج 144 رقم بدل 1764.
- `hog_visual`: صورة للـ cell histograms عشان الـ figures.

## 5. `feature_builder.py`
- `extract_handcrafted(cache, rows, prep)`: بيشغّل الخمس families على كل الصور بالتوازي (4 processes)، وبيقيس وقت كل family لكل صورة بـ `time.perf_counter`.
- `save_matrix / load_matrix`: كل matrix بتتحفظ في `features/<group>/<name>_<split>_X.npy`. الـ ids والـ labels بتاعة كل split في `features/image_ids/` و`features/labels/`.
- `concat_checked(blocks, ids_list)`: **horizontal concatenation = إضافة أعمدة**. بيرفض يكمّل لو ترتيب الـ image ids مختلف بين الـ blocks.
- `validate_matrix`: بيتأكد من عدد الصفوف، وإن الـ ids مطابقة للـ split، وإن مفيش NaN أو Inf، وإن الـ labels في المدى الصح.

## 6. `transformer.py` — Stage 3
- `build_model()`: بيعمل Swin-Tiny من timm وبيحمّل الـ weights الرسمية بتاعة Microsoft (ImageNet-1k) بـ `weights_only=True`، وبعدين `reset_classifier(0)` عشان يشيل الـ head. الموديل في `eval()` وكل `requires_grad=False`، **يعني frozen**.
- `normalise_batch`: بيقسم على 255 وبعدين `(x − mean)/std` بأرقام ImageNet.
- `extract`: batches من 32 صورة تحت `torch.no_grad()`، والناتج vector واحد 768-D لكل صورة.

## 7. `bovw.py` — Stage 4
- `extract_all_sift`: OpenCV SIFT على صور 224 بالـ grayscale. كل keypoint ليه descriptor فيه 128 رقم. **ده matrix صفوفها keypoints، مش صور.**
- `vocabulary_sample`: ≤ 200 descriptor عشوائي من كل صورة **TRAIN بس**.
- `fit_vocabulary`: k-means (مسموح بمكتبة)، والناتج vocabulary شكله V×128.
- `encode`: كل descriptor بيروح لأقرب word (Euclidean بتاعنا)، وبعدين histogram لكل صورة وL1-normalise. **دي الـ BoVW matrix: صف لكل صورة وعمود لكل word.**

## 8. `feature_dictionary.py` — Stage 6
- `build()`: entry لكل عمود في X_ALL فيه: index وname وmethod وfamily وcomputation وpreprocessing وresolution وmatrix وindex_in_matrix.
- `validate()`: بيتأكد إن عدد الأعمدة في كل ملف `.npy` = اللي في الـ dictionary، وإن كل block من ALL يساوي بالظبط الـ matrix بتاعته.

## 9. `feature_selection.py` — Stage 7 (mRMR بمكتبة)
- `mrmr_select`: `mrmr_classif` من مكتبة `mrmr_selection`. الـ relevance = F-statistic، والـ redundancy = |Pearson correlation|، وبيتجمعوا كـ **ratio**: `F(f) / mean|corr(f, selected)|`. الاختيار greedy وبيتعمل fit على TRAIN بس. الناتج **indices** بنطبّقها على VAL وTEST، وبنستخدم **القيم الأصلية** للأعمدة المختارة.

## 10. `scaling.py` — Stage 8
- `Standardizer.fit(X_train)`: mean وstd لكل عمود من TRAIN بس. لو std = 0 بنخليها 1 (العمود الثابت بيبقى كله أصفار بعد الـ scaling).
- `transform(X)`: `(X − mean_TRAIN)/std_TRAIN`. **نفس الأرقام بتتطبق على VAL وTEST.**

## 11. `distances.py` و `knn.py` — Stages 9–10
- `euclidean(Q, T)`: `√(‖q‖² + ‖t‖² − 2 q·t)` بضرب matrices واحد، من غير loop على الأزواج.
- `cosine(Q, T)`: `1 − q·t/(‖q‖‖t‖)`.
- `KNN.neighbours`: بيمشي على batches من الـ queries (ده مسموح)، وفي كل batch: distance matrix ← `argpartition` ← ترتيب.
- `KNN.vote`: عدّ الأصوات (uniform). لو فيه **tie** بنمشي على الجيران من الأقرب للأبعد وناخد أول واحد class بتاعه من الـ classes المتعادلة.
- 1-NN = KNN بـ K=1 وEuclidean.

## 12. `evaluation.py`
- accuracy، وconfusion matrix `C[true, pred]`، وmacro-F1 (متوسط F1 على الـ 37 breed، كل breed ليه نفس الوزن).

## 13. ملفات المراحل
| ملف | المرحلة | بيطلّع |
|---|---|---|
| `stage0_data.py` | الداتا والـ splits | `data/splits/*.npy` و`dataset_index.csv` وتوزيع الـ breeds |
| `stage1_preprocessing.py` | دراسة الـ preprocessing | `table_1_1_preprocessing.csv` و`preprocessing_config.json → SELECTED` |
| `stage2_handcrafted.py` | tuning + extraction | `stage2_descriptor_tuning.csv` و`features/handcrafted/*` |
| `stage3_transformer.py` | Swin-T | `features/transformer/*` و`transformer_meta.json` |
| `stage4_bovw.py` | BoVW | `features/bovw/*` و`features/vocabularies/*` و`stage4_bovw_vocabulary.csv` |
| `stage5_6_matrices.py` | ALL + dictionary | `features/all/*` و`feature_dictionary.json` |
| `stage7_mrmr.py` | mRMR | `features/mrmr/*` و`mrmr_selection.json` |
| `stage8_10_classification.py` | 1-NN + grid | `table_1_2` و`table_1_3` و`predictions` و`confusion matrices` |
| `stage11_mrmr_eval.py` | تقييم mRMR | `table_1_4` |
| `cost_analysis.py` | التكلفة | `table_1_5` |
| `visualization.py` | الرسومات | `results/figures/*.png` |
| `build_outputs.py` | dashboard وdocs وreport | `dashboard/` و`docs/*.md` و`report/*` |
| `main.py` | تشغيل الكل | — |
