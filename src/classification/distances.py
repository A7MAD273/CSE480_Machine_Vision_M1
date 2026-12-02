"""Distances between every query row and every TRAIN row (from scratch, NumPy only).

Q is the query matrix (n_query x D): one row per image we want to classify.
T is the TRAIN matrix (n_train x D): one row per training image.
Both functions return a distance matrix of shape (n_query, n_train):
    distance_matrix[i, j] = distance between query image i and train image j

Euclidean distance
    d(q, t) = sqrt( sum over features of (q - t)^2 )
    We expand the square:  (q - t)^2 = q^2 + t^2 - 2*q*t
    so  d(q, t) = sqrt( |q|^2 + |t|^2 - 2 * (q . t) )
    The part (q . t) for ALL pairs at once is one matrix product Q @ T.T,
    so we do not need a slow loop over every (query, train) pair.

Cosine distance
    d(q, t) = 1 - (q . t) / (|q| * |t|)
    It measures the ANGLE between the two vectors. It ignores the length of the
    vectors; only the direction (the "shape" of the feature profile) matters.
"""
import numpy as np


def euclidean(Q, T):
    """Euclidean distance matrix (n_query, n_train)."""
    Q = np.asarray(Q, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)

    # |q|^2 for every query row  -> shape (n_query,)
    query_squared_lengths = (Q ** 2).sum(axis=1)
    # |t|^2 for every train row  -> shape (n_train,)
    train_squared_lengths = (T ** 2).sum(axis=1)
    # q . t for every pair       -> shape (n_query, n_train)
    dot_products = Q @ T.T

    # Put the three parts together. [:, None] and [None, :] turn the two vectors
    # into a column and a row so they "broadcast" to the full (n_query, n_train) matrix.
    squared_distances = (query_squared_lengths[:, None]
                         + train_squared_lengths[None, :]
                         - 2.0 * dot_products)

    # Rounding can give tiny negative numbers like -1e-12; set them to 0 before sqrt.
    squared_distances = np.maximum(squared_distances, 0.0)
    return np.sqrt(squared_distances)


def cosine(Q, T):
    """Cosine distance matrix (n_query, n_train)."""
    Q = np.asarray(Q, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)

    # Length (norm) of every row. keepdims=True keeps them as columns, shape (n, 1).
    query_lengths = np.linalg.norm(Q, axis=1, keepdims=True)
    train_lengths = np.linalg.norm(T, axis=1, keepdims=True)

    # A zero vector has length 0 and we cannot divide by 0.
    # We replace 0 by 1: the zero vector stays zero, so its similarity is 0
    # and its distance becomes 1.
    query_lengths[query_lengths == 0] = 1.0
    train_lengths[train_lengths == 0] = 1.0

    # Make every row a unit vector (length 1).
    unit_queries = Q / query_lengths
    unit_trains = T / train_lengths

    # For unit vectors, the dot product IS the cosine similarity.
    cosine_similarity = unit_queries @ unit_trains.T
    return 1.0 - cosine_similarity


# Look-up table so the K-NN can pick a distance by its name.
DISTANCES = {"euclidean": euclidean, "cosine": cosine}
