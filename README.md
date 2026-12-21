# CSE480 Machine Vision — Milestones 1 and 2

**Breed recognition on Oxford-IIIT Pet (37 cat and dog breeds)** using three feature-extraction methods, mRMR feature selection, and 1-NN / K-NN classifiers written from scratch.

Ain Shams University · Faculty of Engineering · Mechatronics Engineering Department · Fall 2026

> 📊 An interactive walkthrough of every stage (in Arabic) is in [`dashboard/milestone1/index.html`](dashboard/milestone1/index.html). Open it in a browser.
>
> 🐾 Try the trained networks on your own photo: download the repo and open [`dashboard/pet_tester/index.html`](dashboard/pet_tester/index.html).
>
> 📄 Reports: [`report/milestone1/milestone1_report.pdf`](report/milestone1/milestone1_report.pdf) and [`report/milestone2/milestone2_report.pdf`](report/milestone2/milestone2_report.pdf). Web version with a side menu: `report/milestone2/milestone2_report_web.html` (open it in a browser after cloning; rebuild with `python -m src.milestone2.build_report_web`).

---

## Pipeline

```
Images → Preprocessing → Feature extraction ─┬─ Handcrafted (colour, LBP, GLCM, HOG, pooled HOG)
                                             ├─ Frozen Swin-Tiny backbone (ImageNet)
                                             └─ Bag of Visual Words (SIFT + k-means)
                                                        │
                                   ALL (concatenated) → mRMR → 1-NN / K-NN (NumPy only)
```

- **Splits:** TRAIN 2,944 · VAL 736 · TEST 3,669 (official trainval split stratified by breed; official test set as TEST).
- **Rules:** everything (scaling, vocabularies, mRMR, classifiers) is fit on TRAIN only. All choices are made on VAL. TEST is used once at the end.
- **Final preprocessing:** resize to 64×64, with no filtering, contrast, or normalisation step (chosen by 1-NN VAL accuracy).

## Results (TEST, K-NN tuned on VAL)

| Feature set | # features | TEST accuracy | TEST macro-F1 |
|---|---:|---:|---:|
| Colour | 90 | 5.4 % | 5.3 % |
| LBP | 295 | 6.4 % | 6.4 % |
| GLCM | 80 | 5.5 % | 5.5 % |
| HOG | 1,764 | 9.3 % | 8.9 % |
| Pooled HOG | 144 | 6.0 % | 5.9 % |
| All handcrafted | 2,373 | 10.3 % | 9.8 % |
| **Swin-Tiny backbone (frozen)** | 768 | **89.5 %** | **89.3 %** |
| BoVW (V = 100) | 100 | 9.5 % | 8.9 % |
| ALL (concatenated) | 3,241 | 75.3 % | 74.9 % |
| mRMR, k = 100 on ALL | 100 | 89.3 % | 89.1 % |

All tables from the report (1.1–1.5) are saved as CSV in [`results/milestone1/tables/`](results/milestone1/tables/).

## Milestone 2 — fine-tuned classifiers and segmentation

Same splits as Milestone 1. PyTorch, torchvision pretrained weights, our own training and evaluation loops. Everything was trained on a 4-core CPU (no GPU).

| Part | Model | TEST result |
|---|---|---|
| Classifier (CNN) | EfficientNet-B0 | 92.9 % accuracy, 92.7 % macro-F1 |
| Classifier (transformer) | Swin-Tiny | 93.1 % accuracy, 92.9 % macro-F1 |
| Classifier (our choice) | ConvNeXt-Tiny | 93.8 % accuracy, 93.6 % macro-F1 |
| Best classifier after random search (10 trials, 7 hyper-parameters) | ConvNeXt-Tiny | 93.8 % accuracy, 93.7 % macro-F1 |
| Milestone 1 best (for comparison) | K-NN on frozen Swin-T features | 89.5 % accuracy |
| Semantic segmentation (pet / background / border) | DeepLabV3-MobileNetV3 | 78.1 % mean IoU, 92.4 % pixel accuracy |
| Instance segmentation (pet) | Mask R-CNN ResNet-50 FPN | 75.2 % box AP, 80.5 % mask AP (IoU 0.5:0.95) |

Tables 2.1–2.5 are in [`results/milestone2/tables/`](results/milestone2/tables/), figures in [`results/milestone2/figures/`](results/milestone2/figures/).
A step-by-step explanation of every step, every chosen value and every line of code (in Arabic) is in [`dashboard/milestone2/index.html`](dashboard/milestone2/index.html).

### Code and notebooks

The work is split into 12 numbered steps in `src/milestone2/` and one notebook per team member in `notebooks/milestone2/`:

| Notebook | Steps |
|---|---|
| `member1_data_training_loop_cnn.ipynb` | `step01_prepare_data`, `step02_training_loop`, `step03_cnn_efficientnet` |
| `member2_transformer_convnext_comparison.ipynb` | `step04_transformer_swin`, `step05_convnext`, `step06_compare_classifiers` |
| `member3_tuning_semantic_segmentation.ipynb` | `step07_random_search`, `step08_final_tuned_model`, `step09_semantic_segmentation` |
| `member4_instance_segmentation_cost.ipynb` | `step10_instance_segmentation`, `step11_compare_segmentation`, `step12_accuracy_vs_cost` |

The notebooks read the saved results by default (a few seconds). Set `RETRAIN = True` in a notebook to train again; on a CPU this takes hours. Training needs the dataset in `data/raw/oxford-iiit-pet` and `pip install -r requirements.txt` (adds `torchvision`, `torchmetrics`, `pycocotools`). Trained weights are saved in `data/weights/` and are not committed (about 450 MB).

## Quick start

### Reproduce Table 1.3 without downloading the dataset

The feature matrices and splits are already in the repo, so the notebooks run without the raw images:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/milestone1/demo_reproduce_table_1_3.ipynb   # runs in under a minute
```

### Full run (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.milestone1.data.download_data     :: downloads the dataset (~800 MB, once)
python -m pytest -q tests       :: unit tests
python -m src.milestone1.main              :: all stages (~30–60 min on a laptop CPU)
```

On Linux or macOS, activate the environment with `source .venv/bin/activate` instead.

Run part of the pipeline after the first full run:

| Command | What it does |
|---|---|
| `python -m src.milestone1.main --from 8` | Classification onward, reusing the cached features |
| `python -m src.milestone1.main --from 12` | Re-measure cost (Table 1.5) on your machine |
| `python -m src.milestone1.main --only 13 14` | Regenerate figures, dashboard, and report |
| `python -m src.milestone1.reporting.report` | Rebuild only the report PDF from the saved results |

> ⚠️ Do not delete or regenerate `data/splits/*.npy`. Every result depends on these fixed splits.

## Project structure

Every top-level folder has a `milestone1/` and a `milestone2/` part (where that milestone has files). `data/` is shared by both milestones.

| Folder | Milestone 1 | Milestone 2 |
|---|---|---|
| `src/` | `src/milestone1/` (pipeline, see the tree below) | `src/milestone2/` (step01 ... step12) |
| `notebooks/` | `01`–`08`, one per stage, plus the Table 1.3 demo | one notebook per team member |
| `results/` | `tables/` (CSV), `figures/`, `predictions/`, `metrics/`, `cost_analysis/` | `tables/`, `figures/`, `classifiers/`, `semantic/`, `instance/` |
| `report/` | report PDF, HTML, and Markdown source | report PDF, HTML, and Markdown source |
| `tests/` | pytest tests for the from-scratch algorithms and the feature matrices | tests for the data pipeline and metrics |
| `dashboard/` | interactive explanation of the project (Arabic) | explanation of every step and line of code (Arabic) |
| `tools/` | builds the Milestone 1 notebooks | builds the Milestone 2 notebooks |
| `config/` | all parameters as JSON; values chosen on VAL are written here automatically | – |
| `features/` | feature matrices (`.npy`) per method and split, labels, image IDs, BoVW vocabularies, mRMR outputs, scalers, `feature_dictionary.json` | – |
| `docs/` | code explanations, experiment log, parameter justifications, matrix evolution | – |

Shared: `data/` (`dataset_index.csv`, `breeds.json`, fixed `splits/`; raw images go in `raw/`, not tracked), `src/config.py` (paths), `report/assets/`, `tools/html_to_pdf.js`.

### Inside `src/`

```
src/
├── config.py                   paths and settings shared by everything
├── milestone1/
│   ├── main.py                 runs every stage in order
│   ├── data/                   dataset index, download, TRAIN/VAL/TEST splits
│   ├── preprocessing/          filters, histogram equalisation, normalisation
│   ├── features/
│   │   ├── handcrafted/        colour, LBP, GLCM, HOG, pooled HOG
│   │   ├── transformer.py      frozen Swin-T embeddings
│   │   ├── bovw.py             SIFT + bag of visual words
│   │   ├── feature_builder.py  builds and saves the feature matrices
│   │   └── feature_dictionary.py
│   ├── selection/              mRMR feature selection
│   ├── classification/         distances, K-NN, standardisation, metrics
│   ├── stages/                 stage0 ... stage11, one file per pipeline stage
│   ├── analysis/               cost analysis, VAL/TEST gap
│   └── reporting/              figures, report, dashboard, experiment log
└── milestone2/                 step01 ... step12, build_report.py
```

## What is implemented from scratch

- Preprocessing: mean, Gaussian, and median filters; histogram equalisation; contrast stretching; intensity normalisation.
- Descriptors: colour statistics and histograms, uniform LBP, GLCM statistics, HOG with block normalisation, pooled HOG.
- Classifiers: 1-NN and K-NN with Euclidean and cosine distance, vectorised in NumPy.

Library implementations are used only where the project allows them: the Swin-Tiny backbone (timm/torchvision), SIFT (OpenCV), k-means, and mRMR (`mrmr` package).
