"""Extra analysis: why handcrafted features score much lower on TEST than on VAL.

Observation: the official trainval/test lists of Oxford-IIIT Pet are made of BLOCKS of
consecutive image numbers (e.g. Abyssinian 1-9 -> test, 10-19 -> trainval). Consecutive
numbers often come from the same photo session (same animal/background/lighting).
Our VAL is a random stratified part of trainval, so a VAL image often has a "sibling"
(number +-3) in TRAIN; TEST images do not. We measure, for the VAL images that 1-NN gets
right, how often the nearest TRAIN image is such a sibling, and compare with the rate
expected by chance (random TRAIN image of the same breed).
This does not change any decision; it explains the VAL->TEST drop honestly.
"""
import numpy as np
import pandas as pd

from src import config
from src.milestone1.features.feature_builder import load_matrix
from src.milestone1.classification.scaling import Standardizer
from src.milestone1.classification.knn import KNN


def run():
    df = pd.read_csv(config.DATA_DIR / "dataset_index.csv").set_index("image_id")
    df["num"] = df.image_name.str.rsplit("_", n=1).str[1].astype(int)
    out = {}
    for name in ["color", "lbp", "glcm", "hog", "pooled_hog", "handcrafted", "transformer", "bovw", "all"]:
        Xtr, itr, ytr = load_matrix(name, "train"); Xva, iva, yva = load_matrix(name, "val")
        sc = Standardizer().fit(Xtr)
        idx, _ = KNN(1).fit(sc.transform(Xtr), ytr).neighbours(sc.transform(Xva), 1)
        nb = itr[idx[:, 0]]
        correct = ytr[idx[:, 0]] == yva
        sib = np.abs(df.loc[nb, "num"].values - df.loc[iva, "num"].values) <= 3
        # chance: share of same-breed TRAIN images that are siblings of the VAL image
        tr = df.loc[itr]
        chance = []
        for i in iva:
            same = tr[tr.breed == df.loc[i, "breed"]]
            chance.append(np.mean(np.abs(same.num.values - df.loc[i, "num"]) <= 3))
        out[name] = {"val_1nn_acc": float(correct.mean()),
                     "sibling_share_of_correct": float(sib[correct].mean()) if correct.any() else None,
                     "chance_sibling_share": float(np.mean(chance))}
    t12 = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set")
    for n in out:
        out[n]["test_1nn_acc"] = float(t12.loc[n, "nn1_test_acc"])
    config.save_json(out, config.METRICS_DIR / "val_test_gap_analysis.json")
    print(pd.DataFrame(out).T.round(3))
    return out


if __name__ == "__main__":
    run()
