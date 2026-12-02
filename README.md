# CSE480 Machine Vision — Milestone 1

**Breed recognition on Oxford-IIIT Pet (37 cat and dog breeds)** using three feature-extraction methods, mRMR feature selection, and 1-NN / K-NN classifiers written from scratch.

Ain Shams University · Faculty of Engineering · Mechatronics Engineering Department · Fall 2026

> 📊 An interactive walkthrough of every stage (in Arabic) is in [`dashboard/index.html`](dashboard/index.html). Open it in a browser.
>
> 📄 The full report is in [`report/milestone1_report.pdf`](report/milestone1_report.pdf).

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

All tables from the report (1.1–1.5) are saved as CSV in [`results/tables/`](results/tables/).

## Quick start

### Reproduce Table 1.3 without downloading the dataset

The feature matrices and splits are already in the repo, so the notebooks run without the raw images:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/demo_reproduce_table_1_3.ipynb   # runs in under a minute
```

### Full run (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.data.download_data     :: downloads the dataset (~800 MB, once)
python -m pytest -q tests       :: unit tests
python -m src.main              :: all stages (~30–60 min on a laptop CPU)
```

On Linux or macOS, activate the environment with `source .venv/bin/activate` instead.

Run part of the pipeline after the first full run:

| Command | What it does |
|---|---|
| `python -m src.main --from 8` | Classification onward, reusing the cached features |
| `python -m src.main --from 12` | Re-measure cost (Table 1.5) on your machine |
| `python -m src.main --only 13 14` | Regenerate figures, dashboard, and report |
| `python -m src.reporting.report` | Rebuild only the report PDF from the saved results |

> ⚠️ Do not delete or regenerate `data/splits/*.npy`. Every result depends on these fixed splits.

## Project structure

| Folder | Contents |
|---|---|
| `config/` | All parameters as JSON. Values chosen on VAL are written here automatically. |
| `data/` | `dataset_index.csv`, `breeds.json`, fixed `splits/`. Raw images go in `raw/` (not tracked). |
| `src/` | Source code, grouped by pipeline part (see the tree below). |
| `tests/` | pytest tests for the from-scratch algorithms and the feature matrices. |
| `features/` | Feature matrices (`.npy`) per method and split, labels, image IDs, BoVW vocabularies, mRMR outputs, scalers, and `feature_dictionary.json`. |
| `results/` | `tables/` (CSV), `figures/`, `predictions/`, `metrics/`, `cost_analysis/`. |
| `notebooks/` | `01`–`08`, one per stage, plus the Table 1.3 demo. |
| `dashboard/` | Interactive explanation of the project (Arabic). |
| `docs/` | Code explanations, experiment log, parameter justifications, matrix evolution. |
| `report/` | Milestone 1 report (PDF, HTML, and Markdown source). |
| `tools/` | Scripts that build the notebooks and convert the report to PDF. |

### Inside `src/`

```
src/
├── main.py                 runs every stage in order
├── config.py               paths and settings shared by everything
├── data/                   dataset index, download, TRAIN/VAL/TEST splits
├── preprocessing/          filters, histogram equalisation, normalisation
├── features/
│   ├── handcrafted/        colour, LBP, GLCM, HOG, pooled HOG
│   ├── transformer.py      frozen Swin-T embeddings
│   ├── bovw.py             SIFT + bag of visual words
│   ├── feature_builder.py  builds and saves the feature matrices
│   └── feature_dictionary.py
├── selection/              mRMR feature selection
├── classification/         distances, K-NN, standardisation, metrics
├── stages/                 stage0 ... stage11, one file per pipeline stage
├── analysis/               cost analysis, VAL/TEST gap
└── reporting/              figures, report, dashboard, experiment log
```

## What is implemented from scratch

- Preprocessing: mean, Gaussian, and median filters; histogram equalisation; contrast stretching; intensity normalisation.
- Descriptors: colour statistics and histograms, uniform LBP, GLCM statistics, HOG with block normalisation, pooled HOG.
- Classifiers: 1-NN and K-NN with Euclidean and cosine distance, vectorised in NumPy.

Library implementations are used only where the project allows them: the Swin-Tiny backbone (timm/torchvision), SIFT (OpenCV), k-means, and mRMR (`mrmr` package).
