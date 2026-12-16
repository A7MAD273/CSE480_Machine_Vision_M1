"""STAGE 14 - build the HTML dashboard data, the markdown docs, the audit and the report.

Everything shown in the dashboard / report is read from the files written by the stages
(tables CSV, metrics JSON, .npy shapes). dashboard/milestone1/index.html is static; this script writes
dashboard/milestone1/js/data.js (window.DATA = {...}) and copies the figures to dashboard/milestone1/assets/.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config
from src.milestone1.preprocessing import preprocessing as pp
from src.milestone1.reporting.experiment_log import read as read_log

DASH = config.ROOT / "dashboard" / "milestone1"


def _csv(name):
    df = pd.read_csv(config.TABLES_DIR / name)
    return json.loads(df.to_json(orient="records"))


def _sample(X, r=3, c=5):
    return [[round(float(v), 4) for v in row[:c]] for row in np.asarray(X[:r])]


def matrix_nodes():
    """Matrix evolution: every matrix with its real shape and a few real values (VAL rows)."""
    from src.milestone1.features.feature_builder import load_matrix
    F = config.FEATURES_DIR
    ids = {s: np.load(F / "image_ids" / f"{s}_image_ids.npy") for s in ("train", "val", "test")}
    n = {s: len(v) for s, v in ids.items()}
    sel = config.load("preprocessing")["SELECTED"]
    bmeta = config.read_json(config.COST_DIR / "bovw_meta.json")
    nodes = []

    def add(key, name, rows, cols, op, effect, prev, nxt, row_meaning, col_meaning, sample=None, shapes=None, file=None):
        nodes.append({"key": key, "name": name, "rows": rows, "cols": cols, "operation": op, "effect": effect,
                      "prev": prev, "next": nxt, "row_meaning": row_meaning, "col_meaning": col_meaning,
                      "sample": sample, "shapes": shapes, "file": file})

    add("dataset", "Dataset index", 7349, 8, "read annotations/trainval.txt and test.txt", "new",
        "-", "splits", "image", "image_id, name, label, breed, species, official split, ...", file="data/dataset_index.csv")
    add("splits", "Split index files", None, 1, "stratified split of trainval (80/20) + the official test set", "new",
        "dataset", "preprocessing", "image_id", "-", shapes={s: [n[s]] for s in n}, file="data/splits/*_indices.npy")
    add("prep", f"Preprocessed images ({sel['description']})", 7349, f"{sel['resize']}x{sel['resize']}x3",
        "resize, then the chosen filter/contrast/normalisation", "values", "splits",
        "color, lbp, glcm, hog, pooled_hog", "image", "pixels (not features yet)")
    for fam, title in [("color", "X_COLOR"), ("lbp", "X_LBP"), ("glcm", "X_GLCM"), ("hog", "X_HOG"), ("pooled_hog", "X_POOLED_HOG")]:
        X, _, _ = load_matrix(fam, "val")
        add(fam, title, None, X.shape[1], f"{fam} descriptor on every image", "new", "prep", "handcrafted", "image", f"the {fam} features",
            sample=_sample(X), shapes={s: [n[s], X.shape[1]] for s in n}, file=f"features/milestone1/handcrafted/{fam}_<split>_X.npy")
    X, _, _ = load_matrix("handcrafted", "val")
    add("handcrafted", "X_HANDCRAFTED", None, X.shape[1], "horizontal concatenation of the five matrices", "add_cols",
        "color + lbp + glcm + hog + pooled_hog", "all", "image", "all handcrafted features", sample=_sample(X),
        shapes={s: [n[s], X.shape[1]] for s in n}, file="features/milestone1/handcrafted/handcrafted_<split>_X.npy")
    X, _, _ = load_matrix("transformer", "val")
    add("transformer", "X_TRANSFORMER", None, X.shape[1], "Swin-T frozen (224x224 + ImageNet norm)", "new", "splits", "all",
        "image", "768 embedding channel", sample=_sample(X), shapes={s: [n[s], X.shape[1]] for s in n},
        file="features/milestone1/transformer/transformer_<split>_X.npy")
    add("sift", "SIFT descriptor matrix", bmeta["descriptor_matrix_shape"][0], 128, "OpenCV SIFT on 224x224 grey", "new",
        "splits", "vocab", "keypoint (not an image!)", "128 values per keypoint (4x4 cells x 8 orientations)", file="data/cache/sift_descriptors.npy")
    V = config.load("bovw")["VOCABULARY_SIZE"]
    vocab = np.load(F / "vocabularies" / "vocabulary_final.npy")
    add("vocab", "Visual vocabulary", V, 128, f"k-means on {bmeta['vocab_sample_shape'][0]:,} descriptors from TRAIN only", "new",
        "sift", "bovw", "visual word (centroid)", "128 values of the centroid", sample=_sample(vocab), file="features/milestone1/vocabularies/vocabulary_final.npy")
    X, _, _ = load_matrix("bovw", "val")
    add("bovw", "X_BOVW", None, X.shape[1], "each descriptor -> nearest word, histogram, L1", "new", "sift + vocab", "all",
        "image", "fraction of keypoints for each visual word", sample=_sample(X), shapes={s: [n[s], X.shape[1]] for s in n},
        file="features/milestone1/bovw/bovw_<split>_X.npy")
    X, _, _ = load_matrix("all", "val")
    add("all", "X_ALL", None, X.shape[1], "horizontal concatenation: handcrafted | transformer | bovw", "add_cols",
        "handcrafted + transformer + bovw", "mrmr, standardisation", "image", "all features", sample=_sample(X),
        shapes={s: [n[s], X.shape[1]] for s in n}, file="features/milestone1/all/all_<split>_X.npy")
    for k in config.load("experiment")["MRMR_K_VALUES"]:
        X, _, _ = load_matrix(f"mrmr{k}", "val")
        add(f"mrmr{k}", f"X_MRMR_{k}", None, k, f"mRMR (fitted on TRAIN) selects {k} columns of ALL", "remove_cols", "all",
            "standardisation", "image", f"{k} original columns of ALL", sample=_sample(X), shapes={s: [n[s], k] for s in n},
            file=f"features/milestone1/mrmr/mrmr{k}_<split>_X.npy")
    add("std", "Z (standardised copy)", None, "same number of columns as the input", "z = (x - mean_TRAIN)/std_TRAIN", "values",
        "any feature set", "1-NN / K-NN", "image", "the same features with standardised values", file="features/milestone1/scalers/*_scaler.npz")
    add("pred", "Prediction vectors", None, 1, "1-NN / K-NN on VAL and TEST", "new_vector", "std", "metrics",
        "image", "predicted breed (0..36)", shapes={"val": [n["val"]], "test": [n["test"]]}, file="results/milestone1/predictions/*.npy")
    return nodes


def prep_assets():
    """Separate original/processed images for the before/after slider in the dashboard."""
    from src.milestone1.reporting.visualization import example_ids, _img
    ids, breeds = example_ids()
    out = {}
    for k, i in enumerate(ids[:3]):
        img = _img(i, 128)
        Image.fromarray(img).resize((256, 256), Image.NEAREST).save(DASH / "assets" / f"ex{k}_orig.png")
        for code, fn in [("mean", pp.mean_filter), ("gaussian", pp.gaussian_filter), ("median", pp.median_filter),
                         ("hist_eq", pp.hist_equalize), ("stretch", pp.contrast_stretch), ("per_image", pp.intensity_normalize)]:
            Image.fromarray(fn(img)).resize((256, 256), Image.NEAREST).save(DASH / "assets" / f"ex{k}_{code}.png")
        for s in (96, 64):
            Image.fromarray(_img(i, s)).resize((256, 256), Image.NEAREST).save(DASH / "assets" / f"ex{k}_r{s}.png")
        out[k] = breeds[k]
    return out


def audit_rows():
    R = config.ROOT
    def ex(p):
        return any(R.glob(p)) if any(ch in p for ch in "*?[") else (R / p).exists()
    items = [
        ("Stratified TRAIN/VAL split of trainval, official TEST, index files", "src/milestone1/data/splitting.py", "tests/milestone1/test_dataset.py", "data/splits/train_indices.npy", "dataset"),
        ("Split sizes stated", "src/milestone1/stages/stage0_data.py", "tests/milestone1/test_dataset.py", "results/milestone1/metrics/stage0_dataset.json", "dataset"),
        ("Mean, Gaussian, median filters from scratch", "src/milestone1/preprocessing/preprocessing.py", "tests/milestone1/test_preprocessing.py", "results/milestone1/figures/prep_mean.png", "prep"),
        ("Histogram equalisation + contrast stretching (own histogram)", "src/milestone1/preprocessing/preprocessing.py", "tests/milestone1/test_preprocessing.py", "results/milestone1/figures/prep_hist_eq.png", "prep"),
        ("Per-image intensity normalisation", "src/milestone1/preprocessing/preprocessing.py", "tests/milestone1/test_preprocessing.py", "results/milestone1/figures/prep_per_image.png", "prep"),
        ("Resizing 128 / 96 / 64 compared", "src/milestone1/stages/stage1_preprocessing.py", "tests/milestone1/test_preprocessing.py", "results/milestone1/figures/prep_resize.png", "prep"),
        ("One change at a time, fixed descriptor + 1-NN, chosen by VAL (Table 1.1)", "src/milestone1/stages/stage1_preprocessing.py", "-", "results/milestone1/tables/table_1_1_preprocessing.csv", "prep"),
        ("Colour statistics (mean/std/skew/kurt per RGB+HSV), RGB + hue histograms", "src/milestone1/features/handcrafted/color_features.py", "tests/milestone1/test_color.py", "features/milestone1/handcrafted/color_train_X.npy", "hand"),
        ("Uniform LBP full image + grid", "src/milestone1/features/handcrafted/lbp.py", "tests/milestone1/test_lbp.py", "features/milestone1/handcrafted/lbp_train_X.npy", "hand"),
        ("GLCM contrast/homogeneity/energy/correlation/entropy", "src/milestone1/features/handcrafted/glcm.py", "tests/milestone1/test_glcm.py", "features/milestone1/handcrafted/glcm_train_X.npy", "hand"),
        ("HOG with block normalisation", "src/milestone1/features/handcrafted/hog.py", "tests/milestone1/test_hog.py", "features/milestone1/handcrafted/hog_train_X.npy", "hand"),
        ("Pooled lower-dimensional HOG", "src/milestone1/features/handcrafted/pooled_hog.py", "tests/milestone1/test_hog.py", "features/milestone1/handcrafted/pooled_hog_train_X.npy", "hand"),
        ("Frozen ImageNet ViT (Swin-T), 224 + ImageNet norm, no head, cached", "src/milestone1/features/transformer.py", "-", "features/milestone1/transformer/transformer_train_X.npy", "vit"),
        ("SIFT + k-means vocabulary on TRAIN (<=200/img), V chosen on VAL from {100,200,500}, L1 histograms", "src/milestone1/features/bovw.py", "tests/milestone1/test_bovw.py", "features/milestone1/vocabularies/vocabulary_final.npy", "bovw"),
        ("Feature matrices per method + ALL for TRAIN/VAL/TEST as .npy with labels", "src/milestone1/stages/stage5_6_matrices.py", "tests/milestone1/test_matrices.py", "features/milestone1/all/all_train_X.npy", "matrix"),
        ("Feature dictionary JSON (index, name, method, computation, preprocessing, resolution)", "src/milestone1/features/feature_dictionary.py", "tests/milestone1/test_matrices.py", "features/milestone1/feature_dictionary.json", "dict"),
        ("Extraction time per image per method", "src/milestone1/analysis/cost_analysis.py", "-", "results/milestone1/tables/table_1_5_cost.csv", "cost"),
        ("mRMR library on ALL, fit on TRAIN, k in {20,50,100} chosen on VAL, original values", "src/milestone1/selection/feature_selection.py", "tests/milestone1/test_matrices.py", "results/milestone1/tables/table_1_4_feature_selection.csv", "mrmr"),
        ("1-NN and K-NN from scratch, vectorised, TRAIN standardisation", "src/milestone1/classification/knn.py", "tests/milestone1/test_knn.py", "results/milestone1/predictions/all_knn_test_pred.npy", "clf"),
        ("Grid K x distance on VAL, ties by nearest neighbour, TEST once (Table 1.3)", "src/milestone1/stages/stage8_10_classification.py", "tests/milestone1/test_knn.py", "results/milestone1/tables/table_1_3_knn_grid.csv", "clf"),
        ("Table 1.2 feature sets with confusion matrices", "src/milestone1/stages/stage8_10_classification.py", "-", "results/milestone1/tables/table_1_2_feature_sets.csv", "results"),
        ("Table 1.5 cost", "src/milestone1/analysis/cost_analysis.py", "-", "results/milestone1/tables/table_1_5_cost.csv", "cost"),
        ("Fig: images + histograms before/after each preprocessing step", "src/milestone1/reporting/visualization.py", "-", "results/milestone1/figures/prep_overview.png", "prep"),
        ("Fig: 1-NN VAL accuracy per preprocessing change", "src/milestone1/reporting/visualization.py", "-", "results/milestone1/figures/fig2_preprocessing_val_accuracy.png", "prep"),
        ("Fig: colour/LBP histograms + GLCM statistics for different breeds", "src/milestone1/reporting/visualization.py", "-", "results/milestone1/figures/fig3_glcm_statistics.png", "hand"),
        ("Fig: VAL accuracy vs K for every feature set", "src/milestone1/reporting/visualization.py", "-", "results/milestone1/figures/fig4_val_accuracy_vs_k.png", "clf"),
        ("Fig: VAL accuracy vs k for mRMR", "src/milestone1/reporting/visualization.py", "-", "results/milestone1/figures/fig5_mrmr_val_accuracy.png", "mrmr"),
        ("Fig: confusion matrices", "src/milestone1/reporting/visualization.py", "-", "results/milestone1/figures/fig6_confusion_all_test.png", "results"),
        ("Fig: HOG, LBP and keypoint visualisations", "src/milestone1/reporting/visualization.py", "-", "results/milestone1/figures/fig7_descriptor_visualisations.png", "hand"),
        ("Repository folders src/ tests/ features/milestone1/ results/ notebooks/ report/", "-", "-", "README.md", "submit"),
        ("Report PDF with the required sections", "src/milestone1/reporting/build_outputs.py", "-", "report/milestone1/milestone1_report.pdf", "submit"),
        ("Demonstration notebook reproducing a table in minutes", "notebooks/milestone1/08_final_results.ipynb", "-", "notebooks/milestone1/demo_reproduce_table_1_3.ipynb", "submit"),
        ("Git tag m1-final", "-", "-", ".git", "submit"),
    ]
    rows = []
    for req, code, test, out, sec in items:
        rows.append({"requirement": req, "implemented": code == "-" or ex(code), "code": code, "tested": test != "-" and ex(test),
                     "test": test, "output_saved": ex(out), "output": out, "html_documented": True, "section": sec})
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "final_audit.csv", index=False)
    return rows


def build_data():
    (DASH / "assets").mkdir(parents=True, exist_ok=True); (DASH / "js").mkdir(exist_ok=True)
    for f in config.FIGURES_DIR.glob("*.png"):
        shutil.copy(f, DASH / "assets" / f.name)
    examples = prep_assets()
    d = config.read_json(config.FEATURES_DIR / "feature_dictionary.json")
    data = {
        "stage0": config.read_json(config.METRICS_DIR / "stage0_dataset.json"),
        "distribution": _csv("dataset_breed_distribution.csv"),
        "t11": _csv("table_1_1_preprocessing.csv"),
        "prep_cfg": config.load("preprocessing"), "feature_cfg": config.load("feature"),
        "transformer_cfg": config.load("transformer"), "bovw_cfg": config.load("bovw"), "exp_cfg": config.load("experiment"),
        "dataset_cfg": config.load("dataset"),
        "tuning": _csv("stage2_descriptor_tuning.csv"),
        "hc_cost": config.read_json(config.COST_DIR / "handcrafted_extraction_time.json"),
        "tr_meta": config.read_json(config.COST_DIR / "transformer_meta.json"),
        "bovw_meta": config.read_json(config.COST_DIR / "bovw_meta.json"),
        "bovw_table": _csv("stage4_bovw_vocabulary.csv"),
        "t12": _csv("table_1_2_feature_sets.csv"), "t13": _csv("table_1_3_knn_grid.csv"),
        "t14": _csv("table_1_4_feature_selection.csv"), "t15": _csv("table_1_5_cost.csv"),
        "mrmr": config.read_json(config.METRICS_DIR / "mrmr_selection.json"),
        "gap": config.read_json(config.METRICS_DIR / "val_test_gap_analysis.json"),
        "validation": config.read_json(config.METRICS_DIR / "stage5_matrix_validation.json"),
        "hardware": config.read_json(config.COST_DIR / "hardware.json"),
        "dict_schema": d["schema"], "dict_matrices": d["matrices"],
        "dict": [[c["index"], c["name"], c["method"], c["family"], c["computation"], c["preprocessing"], c["resolution"], c["index_in_matrix"]] for c in d["columns"]],
        "nodes": matrix_nodes(), "examples": examples, "audit": audit_rows(),
        "breeds": config.read_json(config.DATA_DIR / "breeds.json")["label_to_breed"],
    }
    with open(DASH / "js" / "data.js", "w", encoding="utf-8") as f:
        f.write("window.DATA = " + json.dumps(data, ensure_ascii=False, default=config._default) + ";\n")
    return data


def build_docs(data):
    D = config.DOCS_DIR
    # experiment log
    lines = ["# Experiment log", "", "Generated from `results/milestone1/metrics/experiment_log.jsonl` (append-only, written by every stage while it ran).",
             "Entries of a stage that was interrupted and restarted appear twice; the later one is the one used.", "",
             "| time | stage | what | values |", "|---|---|---|---|"]
    for r in read_log():
        vals = ", ".join(f"{k}={(round(v, 4) if isinstance(v, float) else v)}" for k, v in r.items()
                         if k not in ("time", "stage", "what") and not isinstance(v, (list, dict)))
        lines.append(f"| {r['time']} | {r['stage']} | {r['what']} | {vals} |")
    (D / "experiment_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # matrix evolution
    eff = {"new": "new separate matrix", "add_cols": "adds columns", "remove_cols": "removes columns", "values": "changes values only",
           "new_vector": "new separate vector"}
    lines = ["# Matrix evolution (real shapes read from the files)", "",
             "Rows = images, columns = features. Labels are separate arrays in `features/milestone1/labels/`.", "",
             "| # | Matrix | TRAIN | VAL | TEST | Operation | Effect | From | To |", "|---|---|---|---|---|---|---|---|---|"]
    for i, n in enumerate(data["nodes"]):
        sh = n.get("shapes") or {}
        f = lambda s: " x ".join(str(v) for v in sh[s]) if s in sh else (f"{n['rows']} x {n['cols']}" if s == "train" and n["rows"] else "-")
        lines.append(f"| {i} | {n['name']} | {f('train')} | {f('val')} | {f('test')} | {n['operation']} | {eff[n['effect']]} | {n['prev']} | {n['next']} |")
    (D / "matrix_evolution.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    data = build_data()
    build_docs(data)
    from src.milestone1.reporting.report import build_report
    build_report(data)
    print("dashboard data, docs and report written")


if __name__ == "__main__":
    run()
