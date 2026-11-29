"""Vectorised distances between every query row and every TRAIN row (from scratch).

Euclidean: d(q, t) = sqrt(|q|^2 + |t|^2 - 2 q.t)   (one matrix product, no pair loop)
Cosine:    d(q, t) = 1 - q.t / (|q| |t|)            (angle between the vectors;
           ignores the vector length, only the direction/profile matters)
Both return an (n_query, n_train) matrix.
"""
import numpy as np


def euclidean(Q, T):
    Q = np.asarray(Q, dtype=np.float64); T = np.asarray(T, dtype=np.float64)
    d2 = (Q ** 2).sum(1)[:, None] + (T ** 2).sum(1)[None, :] - 2.0 * Q @ T.T
    return np.sqrt(np.maximum(d2, 0.0))          # tiny negatives from rounding -> 0


def cosine(Q, T):
    Q = np.asarray(Q, dtype=np.float64); T = np.asarray(T, dtype=np.float64)
    qn = np.linalg.norm(Q, axis=1, keepdims=True); tn = np.linalg.norm(T, axis=1, keepdims=True)
    qn[qn == 0] = 1.0; tn[tn == 0] = 1.0         # zero vector -> similarity 0, distance 1
    return 1.0 - (Q / qn) @ (T / tn).T


DISTANCES = {"euclidean": euclidean, "cosine": cosine}
