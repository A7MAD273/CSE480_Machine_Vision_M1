import numpy as np

from src.milestone1.classification.knn import KNN
from src.milestone1.classification.evaluation import accuracy, macro_f1, confusion_matrix


def test_1nn_on_training_data_is_perfect():
    X = np.random.default_rng(0).normal(size=(30, 4)); y = np.arange(30) % 3
    assert accuracy(y, KNN(1).fit(X, y).predict(X)) == 1.0


def test_majority_vote():
    X = np.array([[0.], [1], [2], [10]]); y = np.array([0, 1, 1, 2])
    assert KNN(3).fit(X, y).predict(np.array([[0.4]]))[0] == 1


def test_tie_broken_by_nearest_neighbour():
    X = np.array([[0.], [1], [3], [4]]); y = np.array([0, 1, 0, 1])
    # query 0.9: K=4 -> 2 votes each; nearest neighbour is x=1 (class 1)
    assert KNN(4).fit(X, y).predict(np.array([[0.9]]))[0] == 1
    assert KNN(4).fit(X, y).predict(np.array([[0.1]]))[0] == 0


def test_neighbours_match_bruteforce():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 5)); Q = rng.normal(size=(7, 5)); y = rng.integers(0, 4, 50)
    m = KNN(5, "cosine", batch=3).fit(X, y)
    idx, _ = m.neighbours(Q)
    for i, q in enumerate(Q):
        d = 1 - X @ q / np.linalg.norm(X, axis=1) / np.linalg.norm(q)
        assert set(idx[i]) == set(np.argsort(d)[:5])


def test_metrics():
    y = np.array([0, 0, 1, 1]); p = np.array([0, 1, 1, 1])
    assert accuracy(y, p) == 0.75
    assert confusion_matrix(y, p, 2).tolist() == [[1, 1], [0, 2]]
    assert np.isclose(macro_f1(y, p, 2), np.mean([2 / 3, 0.8]))
