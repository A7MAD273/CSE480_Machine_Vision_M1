# Experiment log

Generated from `results/milestone1/metrics/experiment_log.jsonl` (append-only, written by every stage while it ran).
Entries of a stage that was interrupted and restarted appear twice; the later one is the one used.

| time | stage | what | values |
|---|---|---|---|
| 2026-11-29 15:25:25 | stage0 | dataset indexed and split | train=2944, val=736, test=3669 |
| 2026-11-29 15:25:49 | stage0 | resized image caches built |  |
| 2026-11-29 15:26:36 | stage1 | B0 128x128 | val_acc=0.1549, D=3061, ms=19.5874 |
| 2026-11-29 15:26:59 | stage1 | F1 128x128 + mean | val_acc=0.1182, D=3061, ms=23.6671 |
| 2026-11-29 15:27:22 | stage1 | F2 128x128 + gaussian | val_acc=0.1141, D=3061, ms=22.7978 |
| 2026-11-29 15:27:45 | stage1 | F3 128x128 + median | val_acc=0.1359, D=3061, ms=22.9012 |
| 2026-11-29 15:28:06 | stage1 | C1 128x128 + hist_eq | val_acc=0.1372, D=3061, ms=19.681 |
| 2026-11-29 15:28:25 | stage1 | C2 128x128 + stretch | val_acc=0.1413, D=3061, ms=19.4998 |
| 2026-11-29 15:28:45 | stage1 | N1 128x128 + per_image | val_acc=0.1454, D=3061, ms=19.4975 |
| 2026-11-29 15:28:56 | stage1 | R1 96x96 | val_acc=0.1522, D=2197, ms=11.3832 |
| 2026-11-29 15:29:04 | stage1 | R2 64x64 | val_acc=0.1562, D=1621, ms=7.4793 |
| 2026-11-29 15:29:04 | stage1 | final preprocessing selected | config=64x64 |
| 2026-11-29 15:29:47 | stage2 | tune color rgb_bins=8 | val_acc=0.1073, D=66 |
| 2026-11-29 15:29:50 | stage2 | tune color rgb_bins=16 | val_acc=0.1168, D=90 |
| 2026-11-29 15:29:53 | stage2 | tune color rgb_bins=32 | val_acc=0.106, D=138 |
| 2026-11-29 15:29:56 | stage2 | tune color hue_bins=12 | val_acc=0.1073, D=84 |
| 2026-11-29 15:29:59 | stage2 | tune color hue_bins=18 | val_acc=0.1168, D=90 |
| 2026-11-29 15:30:02 | stage2 | tune color hue_bins=36 | val_acc=0.1141, D=108 |
| 2026-11-29 15:30:04 | stage2 | tune lbp lbp_PR=(8, 1) | val_acc=0.1264, D=1003 |
| 2026-11-29 15:30:07 | stage2 | tune lbp lbp_PR=(8, 2) | val_acc=0.1168, D=1003 |
| 2026-11-29 15:32:02 | stage2 | tune color rgb_bins=8 | val_acc=0.1073, D=66 |
| 2026-11-29 15:32:05 | stage2 | tune color rgb_bins=16 | val_acc=0.1168, D=90 |
| 2026-11-29 15:32:07 | stage2 | tune color rgb_bins=32 | val_acc=0.106, D=138 |
| 2026-11-29 15:32:10 | stage2 | tune color hue_bins=12 | val_acc=0.1073, D=84 |
| 2026-11-29 15:32:13 | stage2 | tune color hue_bins=18 | val_acc=0.1168, D=90 |
| 2026-11-29 15:32:16 | stage2 | tune color hue_bins=36 | val_acc=0.1141, D=108 |
| 2026-11-29 15:32:18 | stage2 | tune lbp lbp_PR=(8, 1) | val_acc=0.1264, D=1003 |
| 2026-11-29 15:32:19 | stage2 | tune lbp lbp_PR=(8, 2) | val_acc=0.1168, D=1003 |
| 2026-11-29 15:32:22 | stage2 | tune lbp lbp_PR=(16, 2) | val_acc=0.0774, D=4131 |
| 2026-11-29 15:32:23 | stage2 | tune lbp lbp_grid=(2, 2) | val_acc=0.1277, D=295 |
| 2026-11-29 15:32:24 | stage2 | tune lbp lbp_grid=(3, 3) | val_acc=0.1196, D=590 |
| 2026-11-29 15:32:25 | stage2 | tune lbp lbp_grid=(4, 4) | val_acc=0.1264, D=1003 |
| 2026-11-29 15:32:26 | stage2 | tune glcm glcm_levels=16 | val_acc=0.0761, D=60 |
| 2026-11-29 15:32:27 | stage2 | tune glcm glcm_levels=32 | val_acc=0.072, D=60 |
| 2026-11-29 15:32:28 | stage2 | tune glcm glcm_levels=64 | val_acc=0.0802, D=60 |
| 2026-11-29 15:32:29 | stage2 | tune glcm glcm_distances=[1] | val_acc=0.0707, D=20 |
| 2026-11-29 15:32:31 | stage2 | tune glcm glcm_distances=[1, 2, 4] | val_acc=0.0802, D=60 |
| 2026-11-29 15:32:32 | stage2 | tune glcm glcm_distances=[1, 2, 4, 8] | val_acc=0.0897, D=80 |
| 2026-11-29 15:32:33 | stage2 | tune hog hog_cell=8 | val_acc=0.0965, D=1764 |
| 2026-11-29 15:32:33 | stage2 | tune hog hog_cell=16 | val_acc=0.0883, D=324 |
| 2026-11-29 15:32:34 | stage2 | tune hog hog_cell=32 | val_acc=0.0611, D=36 |
| 2026-11-29 15:32:34 | stage2 | tune hog hog_bins=6 | val_acc=0.0924, D=1176 |
| 2026-11-29 15:32:35 | stage2 | tune hog hog_bins=9 | val_acc=0.0965, D=1764 |
| 2026-11-29 15:32:35 | stage2 | tune hog hog_bins=12 | val_acc=0.0883, D=2352 |
| 2026-11-29 15:32:36 | stage2 | tune pooled_hog pool_grid=2 | val_acc=0.0571, D=36 |
| 2026-11-29 15:32:36 | stage2 | tune pooled_hog pool_grid=3 | val_acc=0.0829, D=81 |
| 2026-11-29 15:32:37 | stage2 | tune pooled_hog pool_grid=4 | val_acc=0.0897, D=144 |
| 2026-11-29 15:32:42 | stage2 | handcrafted train | color=90, lbp=295, glcm=80, hog=1764, pooled_hog=144 |
| 2026-11-29 15:32:43 | stage2 | handcrafted val | color=90, lbp=295, glcm=80, hog=1764, pooled_hog=144 |
| 2026-11-29 15:32:50 | stage2 | handcrafted test | color=90, lbp=295, glcm=80, hog=1764, pooled_hog=144 |
| 2026-11-29 15:35:02 | stage3 | transformer train | s_per_img=0.0438 |
| 2026-11-29 15:35:38 | stage3 | transformer val | s_per_img=0.0485 |
| 2026-11-29 15:38:17 | stage3 | transformer test | s_per_img=0.0433 |
| 2026-11-29 15:38:43 | stage4 | SIFT extracted | total_descriptors=2341055, mean_per_image=318.5542, zero_keypoint_images=0 |
| 2026-11-29 15:38:43 | stage4 | vocabulary sample (TRAIN only) |  |
| 2026-11-29 15:39:10 | stage4 | V=100 | val_acc=0.0707, kmeans_s=24.2605 |
| 2026-11-29 15:39:54 | stage4 | V=200 | val_acc=0.0611, kmeans_s=40.0967 |
| 2026-11-29 15:41:39 | stage4 | V=500 | val_acc=0.0598, kmeans_s=91.6148 |
| 2026-11-29 15:41:39 | stage4 | vocabulary selected | V=100 |
| 2026-11-29 15:41:40 | stage5 | ALL train |  |
| 2026-11-29 15:41:40 | stage5 | ALL val |  |
| 2026-11-29 15:41:40 | stage5 | ALL test |  |
| 2026-11-29 15:41:40 | stage6 | feature dictionary built and validated | n_columns=3241 |
| 2026-11-29 15:41:51 | stage7 | mRMR k=20 | seconds=9.7755, handcrafted=0, transformer=20, bovw=0 |
| 2026-11-29 15:42:09 | stage7 | mRMR k=50 | seconds=17.4763, handcrafted=0, transformer=50, bovw=0 |
| 2026-11-29 15:42:42 | stage7 | mRMR k=100 | seconds=33.6609, handcrafted=0, transformer=100, bovw=0 |
| 2026-11-29 15:42:52 | stage10 | color | nn1_val=0.1168, knn=K=9 cosine, knn_val=0.1209, knn_test=0.054 |
| 2026-11-29 15:42:52 | stage10 | lbp | nn1_val=0.1277, knn=K=3 euclidean, knn_val=0.1223, knn_test=0.0638 |
| 2026-11-29 15:42:53 | stage10 | glcm | nn1_val=0.0897, knn=K=3 euclidean, knn_val=0.0897, knn_test=0.0545 |
| 2026-11-29 15:42:54 | stage10 | hog | nn1_val=0.0965, knn=K=15 cosine, knn_val=0.1304, knn_test=0.0927 |
| 2026-11-29 15:42:54 | stage10 | pooled_hog | nn1_val=0.0897, knn=K=3 cosine, knn_val=0.0951, knn_test=0.06 |
| 2026-11-29 15:42:56 | stage10 | handcrafted | nn1_val=0.1372, knn=K=15 cosine, knn_val=0.163, knn_test=0.103 |
| 2026-11-29 15:42:56 | stage10 | transformer | nn1_val=0.8859, knn=K=3 cosine, knn_val=0.913, knn_test=0.8948 |
| 2026-11-29 15:42:57 | stage10 | bovw | nn1_val=0.0707, knn=K=15 cosine, knn_val=0.1223, knn_test=0.0948 |
| 2026-11-29 15:42:59 | stage10 | all | nn1_val=0.6807, knn=K=5 cosine, knn_val=0.8139, knn_test=0.7531 |
| 2026-11-29 15:42:59 | stage11 | mRMR k=20 | val=0.7921, test=0.7874 |
| 2026-11-29 15:42:59 | stage11 | mRMR k=50 | val=0.8696, test=0.8724 |
| 2026-11-29 15:42:59 | stage11 | mRMR k=100 | val=0.8859, test=0.8929 |
| 2026-11-29 15:55:52 | stage10 | transformer | nn1_val=0.8859, knn=K=3 cosine, knn_val=0.913, knn_test=0.8948 |
| 2026-11-29 15:55:54 | stage10 | color | nn1_val=0.1168, knn=K=9 cosine, knn_val=0.1209, knn_test=0.054 |
| 2026-11-29 15:55:55 | stage10 | lbp | nn1_val=0.1277, knn=K=3 euclidean, knn_val=0.1223, knn_test=0.0638 |
| 2026-11-29 15:55:55 | stage10 | glcm | nn1_val=0.0897, knn=K=3 euclidean, knn_val=0.0897, knn_test=0.0545 |
| 2026-11-29 15:55:56 | stage10 | hog | nn1_val=0.0965, knn=K=15 cosine, knn_val=0.1304, knn_test=0.0927 |
| 2026-11-29 15:55:56 | stage10 | pooled_hog | nn1_val=0.0897, knn=K=3 cosine, knn_val=0.0951, knn_test=0.06 |
| 2026-11-29 15:55:58 | stage10 | handcrafted | nn1_val=0.1372, knn=K=15 cosine, knn_val=0.163, knn_test=0.103 |
| 2026-11-29 15:55:59 | stage10 | transformer | nn1_val=0.8859, knn=K=3 cosine, knn_val=0.913, knn_test=0.8948 |
| 2026-11-29 15:55:59 | stage10 | bovw | nn1_val=0.0707, knn=K=15 cosine, knn_val=0.1223, knn_test=0.0948 |
| 2026-11-29 15:56:02 | stage10 | all | nn1_val=0.6807, knn=K=5 cosine, knn_val=0.8139, knn_test=0.7531 |
