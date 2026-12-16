"""STAGE 6 - feature dictionary (JSON) describing every column.

Schema of features/milestone1/feature_dictionary.json
{
  "schema":   {field: description},
  "matrices": {matrix_name: {"file_pattern", "n_columns", "all_columns": [start, stop)}},
  "columns":  [ {index, name, method, family, computation, preprocessing, resolution,
                 matrix, index_in_matrix}, ... ]          # one entry per column of X_ALL
}
Every family / method matrix is a contiguous block of X_ALL in the same order, so the
entry for column j of e.g. the LBP matrix is columns[matrices['lbp'].all_columns[0] + j].
`validate` checks this against the .npy files on disk.
"""
import numpy as np

from src import config
from src.milestone1.features.handcrafted.color_features import color_names
from src.milestone1.features.handcrafted.lbp import lbp_names
from src.milestone1.features.handcrafted.glcm import glcm_names
from src.milestone1.features.handcrafted.hog import hog_names
from src.milestone1.features.handcrafted.pooled_hog import pooled_hog_names
from src.milestone1.preprocessing.preprocessing import describe

SCHEMA = {
    "index": "column index in X_ALL (0-based)",
    "name": "unique feature name",
    "method": "handcrafted | transformer | bovw",
    "family": "color | lbp | glcm | hog | pooled_hog | transformer | bovw",
    "computation": "how the value is computed",
    "preprocessing": "preprocessing applied to the image before this feature",
    "resolution": "image size the feature was computed on",
    "matrix": "the per-method matrix that contains this column",
    "index_in_matrix": "column index inside that matrix",
}


def build():
    sel = config.load("preprocessing")["SELECTED"]
    size = sel["resize"]
    prep_txt = describe(sel)
    tcfg = config.load("transformer"); bcfg = config.load("bovw")
    blocks = [("color", "handcrafted", *color_names(), prep_txt, f"{size}x{size}"),
              ("lbp", "handcrafted", *lbp_names(), prep_txt, f"{size}x{size}"),
              ("glcm", "handcrafted", *glcm_names(), prep_txt, f"{size}x{size}"),
              ("hog", "handcrafted", *hog_names(size), prep_txt, f"{size}x{size}"),
              ("pooled_hog", "handcrafted", *pooled_hog_names(), prep_txt, f"{size}x{size}")]
    names = [f"swin_emb_{i:03d}" for i in range(768)]
    how = [f"channel {i} of the global-average-pooled final LayerNorm output of frozen {tcfg['TRANSFORMER_BACKBONE']}" for i in range(768)]
    blocks.append(("transformer", "transformer", names, how,
                   "resize 224x224 + ImageNet mean/std normalisation (no other preprocessing)", "224x224"))
    V = bcfg["VOCABULARY_SIZE"]
    names = [f"bovw_word_{i:03d}" for i in range(V)]
    how = [f"fraction of the image's SIFT descriptors whose nearest visual word (k-means, V={V}, TRAIN only) is word {i}; L1-normalised" for i in range(V)]
    blocks.append(("bovw", "bovw", names, how, "resize 224x224, greyscale, OpenCV SIFT", "224x224"))

    columns, matrices, start = [], {}, 0
    for fam, method, nm, hw, prep, res in blocks:
        for j, (n, h) in enumerate(zip(nm, hw)):
            columns.append({"index": start + j, "name": n, "method": method, "family": fam, "computation": h,
                            "preprocessing": prep, "resolution": res, "matrix": fam, "index_in_matrix": j})
        group = "handcrafted" if method == "handcrafted" else method
        matrices[fam] = {"file_pattern": f"features/milestone1/{group}/{fam}_<split>_X.npy", "n_columns": len(nm),
                         "all_columns": [start, start + len(nm)]}
        start += len(nm)
    hc_end = matrices["pooled_hog"]["all_columns"][1]
    matrices["handcrafted"] = {"file_pattern": "features/milestone1/handcrafted/handcrafted_<split>_X.npy", "n_columns": hc_end,
                               "all_columns": [0, hc_end]}
    matrices["all"] = {"file_pattern": "features/milestone1/all/all_<split>_X.npy", "n_columns": start, "all_columns": [0, start]}
    d = {"schema": SCHEMA, "matrices": matrices, "columns": columns,
         "order_of_all": ["color", "lbp", "glcm", "hog", "pooled_hog", "transformer", "bovw"]}
    config.save_json(d, config.FEATURES_DIR / "feature_dictionary.json")
    return d


def validate(d=None):
    """Column count of every matrix file == dictionary, names unique, indices contiguous,
    and each family block of X_ALL equals the family matrix (same values, same order)."""
    from src.milestone1.features.feature_builder import load_matrix
    d = d or config.read_json(config.FEATURES_DIR / "feature_dictionary.json")
    errors = []
    if [c["index"] for c in d["columns"]] != list(range(len(d["columns"]))):
        errors.append("indices not contiguous")
    if len({c["name"] for c in d["columns"]}) != len(d["columns"]):
        errors.append("duplicate names")
    Xall, _, _ = load_matrix("all", "val")
    if Xall.shape[1] != len(d["columns"]):
        errors.append(f"ALL has {Xall.shape[1]} columns, dictionary {len(d['columns'])}")
    for name, m in d["matrices"].items():
        X, _, _ = load_matrix(name, "val")
        if X.shape[1] != m["n_columns"]:
            errors.append(f"{name}: file {X.shape[1]} vs dict {m['n_columns']}")
        a, b = m["all_columns"]
        if not np.array_equal(Xall[:, a:b], X):
            errors.append(f"{name}: block of ALL differs from the {name} matrix")
    return errors
