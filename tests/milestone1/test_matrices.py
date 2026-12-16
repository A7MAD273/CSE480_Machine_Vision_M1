import numpy as np
import pytest

from src import config
from src.milestone1.features.feature_builder import concat_checked, validate_matrix
from src.milestone1.classification.scaling import Standardizer


def test_concat_adds_columns_and_checks_ids():
    a, b = np.ones((3, 2)), np.zeros((3, 4))
    assert concat_checked([a, b], [[1, 2, 3], [1, 2, 3]]).shape == (3, 6)
    with pytest.raises(AssertionError):
        concat_checked([a, b], [[1, 2, 3], [1, 3, 2]])


def test_standardizer_uses_train_stats_only():
    rng = np.random.default_rng(0)
    tr = rng.normal(5, 2, (100, 3)); tr[:, 2] = 7.0          # constant column
    va = rng.normal(5, 2, (10, 3))
    sc = Standardizer().fit(tr)
    z = sc.transform(tr)
    assert np.allclose(z[:, :2].mean(0), 0, atol=1e-5) and np.allclose(z[:, :2].std(0), 1, atol=1e-4)
    assert np.all(z[:, 2] == 0) and sc.n_constant_ == 1
    assert np.allclose(sc.transform(va), (va - tr.mean(0)) / np.where(tr.std(0) == 0, 1, tr.std(0)), atol=1e-5)
    assert sc.transform(va).shape == va.shape                # values change, shape does not


def test_validate_matrix_flags_nan():
    X = np.ones((2, 3)); X[0, 0] = np.nan
    r = validate_matrix(X, np.array([1, 2]), np.array([0, 1]), np.array([1, 2]))
    assert r["finite"] is False and r["rows_match_ids"]


@pytest.mark.skipif(not (config.FEATURES_DIR / "feature_dictionary.json").exists(), reason="features not built")
def test_saved_matrices_and_dictionary_consistent():
    from src.milestone1.features.feature_dictionary import validate
    from src.milestone1.features.feature_builder import load_matrix
    from src.milestone1.data.splitting import load_splits
    assert validate() == []
    s = load_splits()
    for split in ("train", "val", "test"):
        X, ids, y = load_matrix("all", split)
        assert all(validate_matrix(X, ids, y, s[split]).values())


@pytest.mark.skipif(not (config.FEATURES_DIR / "mrmr" / "mrmr20_indices.npy").exists(), reason="mRMR not run")
def test_mrmr_matrices_are_original_columns():
    from src.milestone1.features.feature_builder import load_matrix
    idx = np.load(config.FEATURES_DIR / "mrmr" / "mrmr20_indices.npy")
    Xa, _, _ = load_matrix("all", "val"); Xm, _, _ = load_matrix("mrmr20", "val")
    assert Xm.shape == (Xa.shape[0], 20) and np.array_equal(Xa[:, idx], Xm)
