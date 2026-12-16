import numpy as np

from src.milestone1.features.handcrafted.lbp import uniform_lut, transitions, lbp_codes, lbp_features, lbp_names


def test_uniform_lut_sizes():
    assert uniform_lut(8)[1] == 59 and uniform_lut(16)[1] == 243
    assert transitions(0b00011100, 8) == 2 and transitions(0b01010101, 8) == 8


def test_constant_image_single_pattern():
    codes = lbp_codes(np.full((10, 10), 100, np.uint8), 8, 1)
    lut, _ = uniform_lut(8)
    assert (codes == lut[255]).all()        # every neighbour >= centre -> 11111111


def test_bright_centre_is_pattern_zero():
    g = np.zeros((5, 5), np.uint8); g[2, 2] = 200
    assert lbp_codes(g, 8, 1)[2, 2] == uniform_lut(8)[0][0]   # all neighbours darker -> 00000000


def test_feature_length_and_normalisation():
    img = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    v = lbp_features(img, 8, 1, (4, 4))
    assert v.shape == (59 * 17,) and np.isclose(v[:59].sum(), 1) and np.isclose(v[59:118].sum(), 1)
