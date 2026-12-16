"""Creates the notebooks in notebooks/ (python tools/milestone1/make_notebooks.py) and executes them,
so the saved notebooks contain real outputs. They READ cached results; they do not re-extract."""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
SETUP = """import sys, os
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / 'src').exists():      # walk up from notebooks/milestone1 to the project folder
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, pandas as pd, json
from IPython.display import Image, display
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)"""

NB = {
 "01_dataset_exploration": [
  ("md", "# 01 — Dataset and splits\nWe read the dataset table and the saved splits and check that they are valid. The splits are made **once** with `python -m src.milestone1.main --only 0`."),
  ("code", "from src.milestone1.data.splitting import load_splits, check_no_overlap\ns = load_splits()\nprint({k: len(v) for k, v in s.items()}, 'no overlap:', check_no_overlap(s))"),
  ("code", "df = pd.read_csv('data/dataset_index.csv'); df.head()"),
  ("code", "pd.read_csv('results/milestone1/tables/dataset_breed_distribution.csv').head(10)"),
  ("code", "display(Image('results/milestone1/figures/dataset_examples.png')); display(Image('results/milestone1/figures/dataset_breed_distribution.png'))"),
 ],
 "02_preprocessing": [
  ("md", "# 02 — Preprocessing\nAll operations are written from scratch in `src/milestone1/preprocessing/preprocessing.py`. Here we apply them to one image, then show Table 1.1 (produced by `src/milestone1/stages/stage1_preprocessing.py`)."),
  ("code", "from src.milestone1.preprocessing import preprocessing as pp\nimg = np.load('data/cache/images_128.npy', mmap_mode='r')[0]\nfor name, f in [('mean', pp.mean_filter), ('gaussian', pp.gaussian_filter), ('median', pp.median_filter), ('hist_eq', pp.hist_equalize), ('stretch', pp.contrast_stretch), ('norm', pp.intensity_normalize)]:\n    out = f(np.asarray(img)); print(f'{name:9s} mean {out.mean():6.1f}  std {out.std():5.1f}')"),
  ("code", "pd.read_csv('results/milestone1/tables/table_1_1_preprocessing.csv').iloc[:, :7]"),
  ("code", "print(json.load(open('config/milestone1/preprocessing_config.json'))['SELECTED'])\ndisplay(Image('results/milestone1/figures/fig2_preprocessing_val_accuracy.png'))"),
 ],
 "03_handcrafted_features": [
  ("md", "# 03 — Handcrafted features\nEvery descriptor takes an image and returns a 1-D vector. We check the dimensions on one image, then read the saved matrices."),
  ("code", "from src.milestone1.features.handcrafted.color_features import color_features\nfrom src.milestone1.features.handcrafted.lbp import lbp_features\nfrom src.milestone1.features.handcrafted.glcm import glcm_features\nfrom src.milestone1.features.handcrafted.hog import hog_features\nfrom src.milestone1.features.handcrafted.pooled_hog import pooled_hog_features\nimg = np.asarray(np.load('data/cache/images_64.npy', mmap_mode='r')[0])\nfor f in [color_features, lbp_features, glcm_features, hog_features, pooled_hog_features]:\n    print(f.__name__, f(img).shape)"),
  ("code", "from src.milestone1.features.feature_builder import load_matrix\nfor n in ['color','lbp','glcm','hog','pooled_hog','handcrafted']:\n    X, ids, y = load_matrix(n, 'train'); print(n, X.shape)"),
  ("code", "pd.read_csv('results/milestone1/tables/stage2_descriptor_tuning.csv')"),
  ("code", "display(Image('results/milestone1/figures/fig7_descriptor_visualisations.png'))"),
 ],
 "04_transformer": [
  ("md", "# 04 — Frozen Swin-Tiny\nThe embeddings are computed and saved by `src/milestone1/stages/stage3_transformer.py`. Here we only read the metadata and the matrices."),
  ("code", "meta = json.load(open('results/milestone1/cost_analysis/transformer_meta.json'))\nprint(meta['backbone'], meta['n_parameters'], 'params, trainable', meta['trainable_parameters'])\nfor n, s in meta['shapes']: print(f'{n:45s} {s}')"),
  ("code", "from src.milestone1.features.feature_builder import load_matrix\nX, ids, y = load_matrix('transformer', 'val'); print(X.shape, X[:2, :5])"),
  ("code", "display(Image('results/milestone1/figures/transformer_architecture.png'))"),
 ],
 "05_bovw": [
  ("md", "# 05 — Bag of Visual Words"),
  ("code", "print(json.load(open('results/milestone1/cost_analysis/bovw_meta.json')))\npd.read_csv('results/milestone1/tables/stage4_bovw_vocabulary.csv')"),
  ("code", "V = np.load('features/milestone1/vocabularies/vocabulary_final.npy'); print('vocabulary', V.shape)\nfrom src.milestone1.features.feature_builder import load_matrix\nX, _, _ = load_matrix('bovw', 'train'); print('BoVW TRAIN', X.shape, 'row sums', X.sum(1)[:5])"),
 ],
 "06_mrmr": [
  ("md", "# 06 — mRMR\nThe selection is done in `src/milestone1/stages/stage7_mrmr.py` (fitted on TRAIN only). Here we check that the selected matrices are original columns of ALL."),
  ("code", "sel = json.load(open('results/milestone1/metrics/mrmr_selection.json'))\nprint(sel['package'])\nfor k, r in sel['runs'].items(): print(k, r['selection_time_s'], r['per_method'], r['names'][:5])"),
  ("code", "from src.milestone1.features.feature_builder import load_matrix\nXa, _, _ = load_matrix('all', 'val'); Xm, _, _ = load_matrix('mrmr100', 'val')\nidx = np.load('features/milestone1/mrmr/mrmr100_indices.npy'); print(Xm.shape, np.array_equal(Xa[:, idx], Xm))"),
  ("code", "pd.read_csv('results/milestone1/tables/table_1_4_feature_selection.csv').iloc[:, :8]"),
 ],
 "07_classification": [
  ("md", "# 07 — 1-NN / K-NN\nWe re-run the full grid for one feature set (Swin-T) from the saved features; the result must match Table 1.3."),
  ("code", "from src.milestone1.stages.stage8_10_classification import evaluate_set\nres, grid = evaluate_set('transformer', save=False)\npd.DataFrame(grid)"),
  ("code", "print({k: res[k] for k in ['knn_K','knn_distance','knn_val_acc','knn_test_acc']})"),
 ],
 "08_final_results": [
  ("md", "# 08 — Final results\nAll the required tables (1.1–1.5) from `results/milestone1/tables/`."),
  ("code", "for t in ['table_1_1_preprocessing','table_1_2_feature_sets','table_1_4_feature_selection','table_1_5_cost']:\n    print('=====', t); display(pd.read_csv(f'results/milestone1/tables/{t}.csv').head(25))"),
  ("code", "display(Image('results/milestone1/figures/fig4_val_accuracy_vs_k.png'))"),
 ],
 "demo_reproduce_table_1_3": [
  ("md", "# Demo — reproduce Table 1.3 (K-NN grid) in a few minutes\nLoads the saved features, split indices and labels, runs our from-scratch 1-NN / K-NN on the 9 feature sets, and compares with the saved table. No feature extraction is redone."),
  ("code", "import time\nfrom src.milestone1.data.splitting import load_splits\nfrom src.milestone1.stages.stage8_10_classification import evaluate_set\nsplits = load_splits(); print({k: len(v) for k, v in splits.items()})\nt = time.time(); rows = []\nfor s in ['color','lbp','glcm','hog','pooled_hog','handcrafted','transformer','bovw','all']:\n    _, g = evaluate_set(s, save=False); rows += g\nt13 = pd.DataFrame(rows); print(f'{time.time()-t:.1f} s')"),
  ("code", "t13.pivot_table(index='feature_set', columns=['distance','K'], values='val_acc').round(4)"),
  ("code", "saved = pd.read_csv('results/milestone1/tables/table_1_3_knn_grid.csv')\nprint('identical to saved Table 1.3:', np.allclose(saved.val_acc.values, t13.val_acc.values))\nt13[t13.chosen][['feature_set','K','distance','val_acc','test_acc_chosen_only']]"),
 ],
}

for name, cells in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_code_cell(SETUP)] + [nbf.v4.new_markdown_cell(c) if t == "md" else nbf.v4.new_code_cell(c) for t, c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks" / "milestone1")}}).execute()
    nbf.write(nb, ROOT / "notebooks" / "milestone1" / f"{name}.ipynb")
    print("ok", name)
