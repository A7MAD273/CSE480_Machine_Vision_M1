"""STAGES 9-10 - 1-NN and K-NN classifiers written from scratch with NumPy.

fit:      just store the (standardised) TRAIN matrix and its labels.
predict:  for a batch of query images
           1. distance matrix to all TRAIN images (vectorised, src/classification/distances.py);
           2. indices of the K smallest distances (np.argpartition, then sorted);
           3. uniform majority vote over their labels;
           4. tie (two or more classes with the same top count): walk through the K
              neighbours from nearest to farthest and take the first whose class
              is among the tied classes -> "break ties by the nearest neighbour".
1-NN is the special case K = 1 with the Euclidean distance.
The loop is over BATCHES of query images (allowed); there is no loop over pairs.
"""
import numpy as np

from src.classification.distances import DISTANCES


class KNN:
    def __init__(self, k=1, distance="euclidean", batch=512):
        self.k, self.distance, self.batch = k, distance, batch

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float32)
        self.y_ = np.asarray(y)
        self.n_classes_ = int(self.y_.max()) + 1
        return self

    def neighbours(self, Q, k=None):
        """(n_query, k) indices of the nearest TRAIN rows, nearest first, plus distances."""
        k = k or self.k
        idx_all, d_all = [], []
        for s in range(0, len(Q), self.batch):
            D = DISTANCES[self.distance](Q[s:s + self.batch], self.X_)
            if k < D.shape[1]:
                part = np.argpartition(D, k - 1, axis=1)[:, :k]
            else:
                part = np.tile(np.arange(D.shape[1]), (len(D), 1))
            dpart = np.take_along_axis(D, part, axis=1)
            order = np.argsort(dpart, axis=1, kind="stable")
            idx_all.append(np.take_along_axis(part, order, axis=1))
            d_all.append(np.take_along_axis(dpart, order, axis=1))
        return np.vstack(idx_all), np.vstack(d_all)

    @staticmethod
    def vote(neigh_labels, n_classes):
        """neigh_labels: (n, K) labels ordered nearest first -> (n,) predictions."""
        n, K = neigh_labels.shape
        counts = np.zeros((n, n_classes), dtype=np.int64)
        np.add.at(counts, (np.repeat(np.arange(n), K), neigh_labels.ravel()), 1)
        top = counts.max(axis=1, keepdims=True)
        tied = counts == top                                  # (n, C) classes with the top count
        is_tied = np.take_along_axis(tied, neigh_labels, axis=1)   # (n, K) neighbour in a tied class?
        first = np.argmax(is_tied, axis=1)                    # nearest neighbour in a tied class
        return neigh_labels[np.arange(n), first]

    def predict_from_neighbours(self, idx, k):
        return self.vote(self.y_[idx[:, :k]], self.n_classes_)

    def predict(self, Q):
        idx, _ = self.neighbours(np.asarray(Q, dtype=np.float32))
        return self.predict_from_neighbours(idx, self.k)
