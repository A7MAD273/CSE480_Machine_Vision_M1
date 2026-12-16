import numpy as np

from src.milestone1.features.handcrafted.color_features import moments, color_features, color_names


def test_moments_known_values():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    mu, sd, sk, ku = moments(x)
    assert np.isclose(mu, 2.5) and np.isclose(sd, np.sqrt(1.25)) and np.isclose(sk, 0)
    assert np.isclose(ku, np.mean((x - 2.5) ** 4) / 1.25 ** 2 - 3)
    assert moments(np.array([1.0, 1, 1, 10]))[2] > 0        # right tail -> positive skew


def test_constant_channel_is_safe():
    assert moments(np.full(10, 5.0)) == (5.0, 0.0, 0.0, 0.0)


def test_vector_length_names_and_histograms():
    img = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    v = color_features(img, 16, 18)
    names, how = color_names(16, 18)
    assert v.shape == (24 + 48 + 18,) == (len(names),) and np.isfinite(v).all()
    for k in range(3):
        assert np.isclose(v[24 + 16 * k:24 + 16 * (k + 1)].sum(), 1)
    assert np.isclose(v[-18:].sum(), 1)
