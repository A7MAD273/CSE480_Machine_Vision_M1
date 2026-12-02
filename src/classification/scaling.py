"""STAGE 8 - standardisation with TRAIN statistics only (from scratch).

    z = (x - mean_TRAIN) / std_TRAIN      column by column

Why: K-NN compares images through distances. Without scaling a column measured
in 0..255 (colour mean) would outweigh a column in 0..0.05 (an LBP bin) just
because of its units. After standardisation every column has mean 0 and std 1
on TRAIN, so each feature gets a comparable vote.
The SAME mean/std (from TRAIN) are applied to VAL and TEST: computing them on
VAL/TEST would leak information from those splits.
The matrix shape does not change - only the values.
"""
import numpy as np


class Standardizer:
    def fit(self, X_train):
        X = np.asarray(X_train, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.n_constant_ = int(np.sum(self.std_ < 1e-12))
        self.std_[self.std_ < 1e-12] = 1.0      # constant column -> becomes all zeros, no division by 0
        return self

    def transform(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def save(self, path):
        np.savez(path, mean=self.mean_, std=self.std_)
