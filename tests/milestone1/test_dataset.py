import numpy as np
import pytest

from src import config
from src.milestone1.data import dataset
from src.milestone1.data import splitting


def test_breed_from_name():
    assert dataset.breed_from_name("american_bulldog_12") == "american_bulldog"
    assert dataset.breed_from_name("Abyssinian_1") == "Abyssinian"


def test_stratified_split_proportions_and_disjoint():
    y = np.repeat(np.arange(5), [100, 50, 20, 10, 7])
    tr, va = splitting.stratified_split(y, 0.2, seed=0)
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == len(y)
    for c, n in zip(range(5), [100, 50, 20, 10, 7]):
        assert (y[va] == c).sum() == round(0.2 * n)


def test_split_is_reproducible():
    y = np.repeat(np.arange(3), 30)
    a = splitting.stratified_split(y, 0.2, 42); b = splitting.stratified_split(y, 0.2, 42)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))


@pytest.mark.skipif(not (config.SPLITS_DIR / "train_indices.npy").exists(), reason="splits not built")
def test_saved_splits_real_dataset():
    s = splitting.load_splits()
    assert len(s["train"]) + len(s["val"]) == 3680 and len(s["test"]) == 3669
    assert splitting.check_no_overlap(s)
    ytr = np.load(config.FEATURES_DIR / "labels" / "train_labels.npy")
    assert len(np.unique(ytr)) == 37
