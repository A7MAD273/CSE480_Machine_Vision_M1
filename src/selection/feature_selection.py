"""STAGE 7 - mRMR feature selection with the `mrmr_selection` library (mrmr_classif).

mRMR = minimum Redundancy, Maximum Relevance. It is GREEDY (picks one feature per step):

    Step 1: take the feature with the highest relevance.
    Every next step: for each feature f that is not chosen yet, compute
        score(f) = relevance(f) / mean over chosen features s of |redundancy(f, s)|
    and add the feature with the highest score. Repeat until we have k features.

    relevance   = ANOVA F-statistic between the feature and the 37 breed labels ('f')
                  (big when the feature's mean is very different between breeds)
    redundancy  = absolute Pearson correlation with the features already chosen ('c')
                  (big when the feature just repeats information we already have)
    combination = RATIO (relevance divided by mean redundancy, the "FCQ" variant),
                  not a difference.

It is fitted on TRAIN only, on the raw (unscaled) values: the F-statistic and the
correlation do not change when a feature is scaled. The chosen column numbers are then
used unchanged on VAL and TEST, and we keep the ORIGINAL values of those columns
(not the scores).

Matrix view: X_ALL (N x D_all) -> keep only the chosen columns -> X_MRMR_k (N x k).
"""
import time

import numpy as np
import pandas as pd


def mrmr_select(X_train, y_train, k, names):
    """Choose k columns of X_train with mRMR.

    X_train : (n_train, D) feature matrix
    y_train : (n_train,) breed labels
    k       : how many features to keep
    names   : list of D column names

    Returns (chosen_column_numbers, seconds_taken).
    """
    from mrmr import mrmr_classif

    # The library wants a pandas table with named columns.
    train_table = pd.DataFrame(np.asarray(X_train, dtype=np.float64), columns=names)
    train_labels = pd.Series(y_train)

    start_time = time.perf_counter()
    chosen_names = mrmr_classif(
        X=train_table,
        y=train_labels,
        K=k,
        relevance="f",          # ANOVA F-statistic
        redundancy="c",         # absolute Pearson correlation
        denominator="mean",     # relevance / MEAN redundancy (ratio variant)
        show_progress=False,
        n_jobs=4,
    )
    seconds_taken = time.perf_counter() - start_time

    # The library returns column NAMES; turn them into column NUMBERS.
    column_number_of = {}
    for column_number, name in enumerate(names):
        column_number_of[name] = column_number

    chosen_columns = [column_number_of[name] for name in chosen_names]
    return np.array(chosen_columns, dtype=np.int64), seconds_taken


def package_info():
    """Short description of the library settings, written into the report."""
    from importlib.metadata import version
    return {
        "package": "mrmr_selection",
        "version": version("mrmr_selection"),
        "function": "mrmr.mrmr_classif",
        "relevance": "F-statistic (ANOVA, sklearn f_classif) between each feature and the label",
        "redundancy": "absolute Pearson correlation between features",
        "combination": "ratio: relevance / mean(redundancy with already-selected features) (denominator='mean')",
        "greedy": True,
    }
