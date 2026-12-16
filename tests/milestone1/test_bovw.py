import numpy as np

from src.milestone1.features.bovw import encode, vocabulary_sample


def test_encode_histogram():
    vocab = np.array([[0.0] * 128, [10.0] * 128], np.float32)
    desc = np.array([[1.0] * 128, [9.0] * 128, [8.0] * 128], np.float32)
    offsets = np.array([0, 3, 3])                         # image 1 has no descriptor
    H = encode(desc, offsets, np.array([0, 1]), vocab)
    assert np.allclose(H[0], [1 / 3, 2 / 3]) and np.allclose(H[1], 0)   # empty image kept as zeros


def test_vocabulary_sample_cap():
    desc = np.arange(500 * 128).reshape(500, 128) % 255
    offsets = np.array([0, 300, 500])
    s = vocabulary_sample(desc, offsets, [0, 1], 200, 0)
    assert s.shape == (400, 128)
