import numpy as np

from src.milestone1.classification.distances import euclidean, cosine

rng = np.random.default_rng(0)
Q, T = rng.normal(size=(5, 7)), rng.normal(size=(9, 7))


def test_euclidean_matches_loop():
    ref = np.array([[np.sqrt(np.sum((q - t) ** 2)) for t in T] for q in Q])
    assert np.allclose(euclidean(Q, T), ref, atol=1e-9)


def test_cosine_matches_loop_and_scale_invariance():
    ref = np.array([[1 - q @ t / np.linalg.norm(q) / np.linalg.norm(t) for t in T] for q in Q])
    assert np.allclose(cosine(Q, T), ref) and np.allclose(cosine(3 * Q, T), ref)


def test_zero_vector_and_self_distance():
    assert np.allclose(np.diag(euclidean(Q, Q)), 0, atol=1e-6)
    assert np.isfinite(cosine(np.zeros((1, 7)), T)).all()
