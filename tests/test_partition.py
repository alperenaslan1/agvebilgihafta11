import numpy as np

from fliot.partition import dirichlet_partition, iid_partition


def test_dirichlet_covers_all_once():
    y = np.repeat(np.arange(8), 500)
    parts = dirichlet_partition(y, 10, 0.1, seed=0)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(y) and len(np.unique(allidx)) == len(y)


def test_dirichlet_min_size_and_deterministic():
    y = np.repeat(np.arange(8), 500)
    a = dirichlet_partition(y, 10, 0.1, seed=0)
    b = dirichlet_partition(y, 10, 0.1, seed=0)
    assert all(len(p) >= 10 for p in a) and all(np.array_equal(p, q) for p, q in zip(a, b))


def test_small_alpha_is_skewed_large_alpha_is_not():
    y = np.repeat(np.arange(8), 500)
    share = lambda ps: np.mean([np.bincount(y[p], minlength=8).max() / len(p) for p in ps])
    assert share(dirichlet_partition(y, 10, 0.1, 0)) > 0.6
    assert share(dirichlet_partition(y, 10, 100.0, 0)) < 0.3


def test_iid_balanced():
    y = np.repeat(np.arange(8), 500)
    parts = iid_partition(y, 10, 0)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
