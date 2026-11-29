# Matrix evolution (الأبعاد الحقيقية من الملفات)

Rows = images, columns = features. Labels are separate arrays in `features/labels/`.

| # | Matrix | TRAIN | VAL | TEST | Operation | Effect | From | To |
|---|---|---|---|---|---|---|---|---|
| 0 | Dataset index | 7349 x 8 | - | - | قراءة annotations/trainval.txt و test.txt | matrix جديدة مستقلة | - | splits |
| 1 | Split index files | 2944 | 736 | 3669 | stratified split للـ trainval (80/20) + الـ test الرسمي | matrix جديدة مستقلة | dataset | preprocessing |
| 2 | Preprocessed images (64x64) | 7349 x 64x64x3 | - | - | resize ثم filter/contrast/normalisation حسب الاختيار | تغيير القيم بس | splits | color, lbp, glcm, hog, pooled_hog |
| 3 | X_COLOR | 2944 x 90 | 736 x 90 | 3669 x 90 | descriptor color على كل صورة | matrix جديدة مستقلة | prep | handcrafted |
| 4 | X_LBP | 2944 x 295 | 736 x 295 | 3669 x 295 | descriptor lbp على كل صورة | matrix جديدة مستقلة | prep | handcrafted |
| 5 | X_GLCM | 2944 x 80 | 736 x 80 | 3669 x 80 | descriptor glcm على كل صورة | matrix جديدة مستقلة | prep | handcrafted |
| 6 | X_HOG | 2944 x 1764 | 736 x 1764 | 3669 x 1764 | descriptor hog على كل صورة | matrix جديدة مستقلة | prep | handcrafted |
| 7 | X_POOLED_HOG | 2944 x 144 | 736 x 144 | 3669 x 144 | descriptor pooled_hog على كل صورة | matrix جديدة مستقلة | prep | handcrafted |
| 8 | X_HANDCRAFTED | 2944 x 2373 | 736 x 2373 | 3669 x 2373 | horizontal concatenation للخمس matrices | إضافة أعمدة | color + lbp + glcm + hog + pooled_hog | all |
| 9 | X_TRANSFORMER | 2944 x 768 | 736 x 768 | 3669 x 768 | Swin-T frozen (224x224 + ImageNet norm) | matrix جديدة مستقلة | splits | all |
| 10 | SIFT descriptor matrix | 2341055 x 128 | - | - | OpenCV SIFT على 224x224 grey | matrix جديدة مستقلة | splits | vocab |
| 11 | Visual vocabulary | 100 x 128 | - | - | k-means على 539,591 descriptor من TRAIN بس | matrix جديدة مستقلة | sift | bovw |
| 12 | X_BOVW | 2944 x 100 | 736 x 100 | 3669 x 100 | كل descriptor -> أقرب word، histogram، L1 | matrix جديدة مستقلة | sift + vocab | all |
| 13 | X_ALL | 2944 x 3241 | 736 x 3241 | 3669 x 3241 | horizontal concatenation: handcrafted | transformer | bovw | إضافة أعمدة | handcrafted + transformer + bovw | mrmr, standardisation |
| 14 | X_MRMR_20 | 2944 x 20 | 736 x 20 | 3669 x 20 | mRMR (fit على TRAIN) بيختار 20 عمود من ALL | حذف أعمدة | all | standardisation |
| 15 | X_MRMR_50 | 2944 x 50 | 736 x 50 | 3669 x 50 | mRMR (fit على TRAIN) بيختار 50 عمود من ALL | حذف أعمدة | all | standardisation |
| 16 | X_MRMR_100 | 2944 x 100 | 736 x 100 | 3669 x 100 | mRMR (fit على TRAIN) بيختار 100 عمود من ALL | حذف أعمدة | all | standardisation |
| 17 | Z (standardised copy) | - | - | - | z = (x - mean_TRAIN)/std_TRAIN | تغيير القيم بس | أي feature set | 1-NN / K-NN |
| 18 | Prediction vectors | - | 736 | 3669 | 1-NN / K-NN على VAL و TEST | vector جديد منفصل | std | metrics |
