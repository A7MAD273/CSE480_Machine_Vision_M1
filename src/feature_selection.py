"""STAGE 7 - mRMR feature selection with the `mrmr_selection` library (mrmr_classif).

mRMR is greedy. Step 1 takes the feature with the highest relevance. At every next step,
for each remaining feature f:
    score(f) = relevance(f) / mean_{s in selected} |redundancy(f, s)|
and the feature with the highest score is added.
  relevance  = ANOVA F-statistic between the feature and the 37 breed labels ('f')
  redundancy = absolute Pearson correlation with the already-selected features ('c')
  combination = RATIO (relevance divided by mean redundancy, the "FCQ" variant), not a difference.
Fitted on TRAIN only (raw, unscaled values: the F-statistic and correlation do not depend
on the scale). The chosen column indices are then applied unchanged to VAL and TEST, and
the ORIGINAL values of those columns are passed on (not scores).
Matrix view: X_ALL (N x D_all) -> remove columns -> X_MRMR_k (N x k).
"""
import time

import numpy as np
import pandas as pd


def mrmr_select(X_train, y_train, k, names):
    from mrmr import mrmr_classif
    df = pd.DataFrame(np.asarray(X_train, dtype=np.float64), columns=names)
    t = time.perf_counter()
    sel = mrmr_classif(X=df, y=pd.Series(y_train), K=k, relevance="f", redundancy="c",
                       denominator="mean", show_progress=False, n_jobs=4)
    dt = time.perf_counter() - t
    pos = {n: i for i, n in enumerate(names)}
    return np.array([pos[n] for n in sel], dtype=np.int64), dt


def package_info():
    from importlib.metadata import version
    return {"package": "mrmr_selection", "version": version("mrmr_selection"), "function": "mrmr.mrmr_classif",
            "relevance": "F-statistic (ANOVA, sklearn f_classif) between each feature and the label",
            "redundancy": "absolute Pearson correlation between features",
            "combination": "ratio: relevance / mean(redundancy with already-selected features) (denominator='mean')",
            "greedy": True}
