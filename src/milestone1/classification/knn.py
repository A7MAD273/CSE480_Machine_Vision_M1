"""STAGES 9-10 - 1-NN and K-NN classifiers written from scratch with NumPy.

fit
    Nothing is "learned". We just store the (standardised) TRAIN matrix and its labels.

predict (for a batch of query images)
    1. Compute the distance from every query image to every TRAIN image
       (one matrix at once, see src/milestone1/classification/distances.py).
    2. For every query, find the K TRAIN images with the smallest distance,
       ordered from nearest to farthest.
    3. Majority vote: the class that appears most often among those K neighbours wins
       (every neighbour has one equal vote).
    4. Tie (two or more classes share the top count): go through the K neighbours
       from nearest to farthest and take the first one whose class is one of the
       tied classes. This is "break ties by the nearest neighbour".

1-NN is simply K = 1 with the Euclidean distance.
We loop over BATCHES of query images (to save memory), never over single pairs.
"""
import numpy as np

from src.milestone1.classification.distances import DISTANCES


class KNN:
    def __init__(self, k=1, distance="euclidean", batch=512):
        self.k = k                    # number of neighbours that vote
        self.distance = distance      # "euclidean" or "cosine"
        self.batch = batch            # how many query images per distance matrix

    def fit(self, X, y):
        """Store the TRAIN matrix X (n_train x D) and labels y (n_train,)."""
        self.X_ = np.asarray(X, dtype=np.float32)
        self.y_ = np.asarray(y)
        self.n_classes_ = int(self.y_.max()) + 1    # labels are 0..36 -> 37 classes
        return self

    def neighbours(self, Q, k=None):
        """Find the k nearest TRAIN rows of every query row.

        Returns two (n_query, k) arrays, nearest first:
            neighbour_indices   - row numbers in the TRAIN matrix
            neighbour_distances - their distances
        """
        if not k:
            k = self.k
        distance_function = DISTANCES[self.distance]
        n_train = self.X_.shape[0]

        all_indices = []
        all_distances = []

        # Work on `self.batch` query images at a time.
        for start in range(0, len(Q), self.batch):
            query_batch = Q[start:start + self.batch]

            # Step 1: distance matrix (batch_size, n_train).
            D = distance_function(query_batch, self.X_)

            # Step 2a: get the k smallest distances in each row (not yet in order).
            #   np.argpartition is faster than a full sort: it only guarantees that the
            #   first k columns are the k smallest ones.
            if k < n_train:
                k_smallest = np.argpartition(D, k - 1, axis=1)[:, :k]
            else:
                # k is as big as the TRAIN set: every TRAIN image is a neighbour.
                k_smallest = np.tile(np.arange(n_train), (len(D), 1))

            # Distances of those k candidates.
            k_smallest_distances = np.take_along_axis(D, k_smallest, axis=1)

            # Step 2b: sort the k candidates from nearest to farthest.
            #   "stable" keeps the original order when two distances are equal.
            order = np.argsort(k_smallest_distances, axis=1, kind="stable")
            sorted_indices = np.take_along_axis(k_smallest, order, axis=1)
            sorted_distances = np.take_along_axis(k_smallest_distances, order, axis=1)

            all_indices.append(sorted_indices)
            all_distances.append(sorted_distances)

        # Stack the batches back into one big array.
        return np.vstack(all_indices), np.vstack(all_distances)

    @staticmethod
    def vote(neigh_labels, n_classes):
        """Majority vote with nearest-neighbour tie-break.

        neigh_labels : (n_query, K) labels of the neighbours, nearest first.
        Returns      : (n_query,) predicted labels.
        """
        n_query = neigh_labels.shape[0]
        predictions = np.empty(n_query, dtype=neigh_labels.dtype)

        for i in range(n_query):
            labels_of_neighbours = neigh_labels[i]     # e.g. [3, 5, 3, 5, 1]

            # Count the votes of every class. counts[c] = how many neighbours have class c.
            counts = np.bincount(labels_of_neighbours, minlength=n_classes)

            # Classes that have the highest number of votes (one class, or several on a tie).
            highest_count = counts.max()
            tied_classes = set(np.flatnonzero(counts == highest_count))

            # Walk from the nearest neighbour outwards; the first neighbour whose
            # class is among the winners decides. With no tie this is just the winner.
            for label in labels_of_neighbours:
                if label in tied_classes:
                    predictions[i] = label
                    break

        return predictions

    def predict_from_neighbours(self, idx, k):
        """Predict using the first k columns of an already-computed neighbour table.

        This lets us try many values of k after computing the neighbours only once.
        """
        nearest_k = idx[:, :k]                 # (n_query, k) TRAIN row numbers
        neighbour_labels = self.y_[nearest_k]  # their labels
        return self.vote(neighbour_labels, self.n_classes_)

    def predict(self, Q):
        """Predict the class of every row of Q."""
        Q = np.asarray(Q, dtype=np.float32)
        neighbour_indices, _ = self.neighbours(Q)
        return self.predict_from_neighbours(neighbour_indices, self.k)
