import numpy as np

from src.milestone1.features.handcrafted.glcm import glcm, glcm_stats, quantize, glcm_features


def test_glcm_small_known_matrix():
    q = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 1]])
    P = glcm(q, 0, 1, 2)                      # horizontal neighbour, symmetric
    # pairs: (0,0)x2 (0,1)x2 (1,1)x2 -> symmetric counts [[4,2],[2,4]] / 12
    assert np.allclose(P, np.array([[4, 2], [2, 4]]) / 12)


def test_constant_image_stats():
    P = glcm(np.zeros((8, 8), int), 0, 1, 8)
    c, h, e, corr, ent = glcm_stats(P)
    assert c == 0 and np.isclose(h, 1) and np.isclose(e, 1) and np.isclose(ent, 0)


def test_quantize_and_length():
    assert quantize(np.array([0, 7, 8, 255]), 32).tolist() == [0, 0, 1, 31]
    img = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    v = glcm_features(img, [1, 2], [0, 45, 90, 135], 16)
    assert v.shape == (2 * 4 * 5,) and np.isfinite(v).all()
