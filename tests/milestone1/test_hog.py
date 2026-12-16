import numpy as np

from src.milestone1.features.handcrafted.hog import gradients, cell_histograms, l2_hys, hog_features, hog_dim
from src.milestone1.features.handcrafted.pooled_hog import pooled_hog_features


def test_vertical_edge_gives_horizontal_gradient():
    g = np.zeros((16, 16)); g[:, 8:] = 255
    gx, gy, mag, ang = gradients(g)
    assert gy.sum() == 0 and gx[:, 8].min() > 0 and np.allclose(ang[mag > 0] % 180, 0)
    h = cell_histograms(g, 8, 9)
    assert h.shape == (2, 2, 9) and h[:, :, [0, 8]].sum() > 0.99 * h.sum()   # 0 deg votes go to bins 0 / 8


def test_l2hys_clipping():
    v = l2_hys(np.array([[10.0, 0, 0, 0]]))
    assert np.isclose(np.linalg.norm(v), 1)
    v = l2_hys(np.array([[1.0, 1, 1, 1, 1, 1, 1, 1, 1, 100]]))
    assert np.isclose(np.linalg.norm(v), 1)


def test_dimensions():
    img = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    v = hog_features(img, 8, 2, 9)
    assert v.shape == (hog_dim(64, 8, 2, 9),) == (7 * 7 * 36,)
    p = pooled_hog_features(img, 4)
    assert p.shape == (4 * 4 * 9,) or p.shape[0] % 16 == 0
    assert np.isclose(np.linalg.norm(p), 1, atol=1e-5)
