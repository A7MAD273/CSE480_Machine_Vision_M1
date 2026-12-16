# Matrix evolution (real shapes read from the files)

Rows = images, columns = features. Labels are separate arrays in `features/milestone1/labels/`.

| # | Matrix | TRAIN | VAL | TEST | Operation | Effect | From | To |
|---|---|---|---|---|---|---|---|---|
| 0 | Dataset index | 7349 x 8 | - | - | read annotations/trainval.txt and test.txt | new separate matrix | - | splits |
| 1 | Split index files | 2944 | 736 | 3669 | stratified split of trainval (80/20) + the official test set | new separate matrix | dataset | preprocessing |
| 2 | Preprocessed images (64x64) | 7349 x 64x64x3 | - | - | resize, then the chosen filter/contrast/normalisation | changes values only | splits | color, lbp, glcm, hog, pooled_hog |
| 3 | X_COLOR | 2944 x 90 | 736 x 90 | 3669 x 90 | color descriptor on every image | new separate matrix | prep | handcrafted |
| 4 | X_LBP | 2944 x 295 | 736 x 295 | 3669 x 295 | lbp descriptor on every image | new separate matrix | prep | handcrafted |
| 5 | X_GLCM | 2944 x 80 | 736 x 80 | 3669 x 80 | glcm descriptor on every image | new separate matrix | prep | handcrafted |
| 6 | X_HOG | 2944 x 1764 | 736 x 1764 | 3669 x 1764 | hog descriptor on every image | new separate matrix | prep | handcrafted |
| 7 | X_POOLED_HOG | 2944 x 144 | 736 x 144 | 3669 x 144 | pooled_hog descriptor on every image | new separate matrix | prep | handcrafted |
| 8 | X_HANDCRAFTED | 2944 x 2373 | 736 x 2373 | 3669 x 2373 | horizontal concatenation of the five matrices | adds columns | color + lbp + glcm + hog + pooled_hog | all |
| 9 | X_TRANSFORMER | 2944 x 768 | 736 x 768 | 3669 x 768 | Swin-T frozen (224x224 + ImageNet norm) | new separate matrix | splits | all |
| 10 | SIFT descriptor matrix | 2341055 x 128 | - | - | OpenCV SIFT on 224x224 grey | new separate matrix | splits | vocab |
| 11 | Visual vocabulary | 100 x 128 | - | - | k-means on 539,591 descriptors from TRAIN only | new separate matrix | sift | bovw |
| 12 | X_BOVW | 2944 x 100 | 736 x 100 | 3669 x 100 | each descriptor -> nearest word, histogram, L1 | new separate matrix | sift + vocab | all |
| 13 | X_ALL | 2944 x 3241 | 736 x 3241 | 3669 x 3241 | horizontal concatenation: handcrafted | transformer | bovw | adds columns | handcrafted + transformer + bovw | mrmr, standardisation |
| 14 | X_MRMR_20 | 2944 x 20 | 736 x 20 | 3669 x 20 | mRMR (fitted on TRAIN) selects 20 columns of ALL | removes columns | all | standardisation |
| 15 | X_MRMR_50 | 2944 x 50 | 736 x 50 | 3669 x 50 | mRMR (fitted on TRAIN) selects 50 columns of ALL | removes columns | all | standardisation |
| 16 | X_MRMR_100 | 2944 x 100 | 736 x 100 | 3669 x 100 | mRMR (fitted on TRAIN) selects 100 columns of ALL | removes columns | all | standardisation |
| 17 | Z (standardised copy) | - | - | - | z = (x - mean_TRAIN)/std_TRAIN | changes values only | any feature set | 1-NN / K-NN |
| 18 | Prediction vectors | - | 736 | 3669 | 1-NN / K-NN on VAL and TEST | new separate vector | std | metrics |
