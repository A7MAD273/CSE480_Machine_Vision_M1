import numpy as np

from src.milestone1.preprocessing import preprocessing as pp

rng = np.random.default_rng(0)
IMG = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)


def test_delta_kernel_is_identity():
    k = np.zeros((3, 3)); k[1, 1] = 1
    g = IMG[..., 0].astype(float)
    assert np.allclose(pp.convolve2d(g, k), g)


def test_convolution_matches_manual_sum():
    g = IMG[..., 0].astype(float); k = rng.random((3, 3))
    out = pp.convolve2d(g, k)
    y, x = 10, 12
    assert np.isclose(out[y, x], np.sum(g[y - 1:y + 2, x - 1:x + 2] * k))


def test_kernels():
    assert np.isclose(pp.mean_kernel(3).sum(), 1)
    g = pp.gaussian_kernel(5, 1.0)
    assert np.isclose(g.sum(), 1) and np.allclose(g, g.T) and g[2, 2] == g.max()


def test_filters_keep_constant_image_and_shape():
    c = np.full((16, 16, 3), 77, np.uint8)
    for f in (pp.mean_filter, pp.gaussian_filter, pp.median_filter):
        out = f(c)
        assert out.shape == c.shape and out.dtype == np.uint8 and (out == 77).all()


def test_median_removes_spike():
    c = np.full((9, 9, 3), 50, np.uint8); c[4, 4] = 255
    assert (pp.median_filter(c) == 50).all()
    assert pp.mean_filter(c)[4, 4, 0] > 50          # the mean filter only spreads it


def test_histogram_and_equalisation():
    ch = rng.integers(100, 140, (64, 64), dtype=np.uint8)
    h = pp.histogram256(ch)
    assert h.sum() == ch.size and h[:100].sum() == 0
    eq = pp.equalize_channel(ch)
    assert eq.min() == 0 and eq.max() == 255
    assert np.all(np.diff(eq.ravel()[np.argsort(ch.ravel(), kind="stable")].astype(int)) >= 0)   # monotone


def test_stretch_maps_range():
    ch = np.tile(np.arange(100, 151, dtype=np.uint8), (20, 1))
    out = pp.stretch_channel(ch, 0, 100)
    assert out.min() == 0 and out.max() == 255


def test_normalisation_target_moments():
    out = pp.intensity_normalize(rng.integers(60, 120, (64, 64, 3), dtype=np.uint8), 128, 30).astype(float)
    assert np.allclose(out.mean(axis=(0, 1)), 128, atol=1.5) and np.allclose(out.std(axis=(0, 1)), 30, atol=1.5)


def test_pipeline_shape():
    cfg = {"resize": 24, "filter": "gaussian", "contrast": "hist_eq", "normalisation": "per_image"}
    out = pp.apply_pipeline(IMG, cfg)
    assert out.shape == (24, 24, 3) and out.dtype == np.uint8
