"""Federated client partitioning (Dirichlet non-IID and IID) over train-split windows."""
import argparse
from pathlib import Path

import numpy as np

from fliot.data import load_split, window_labels

ALPHAS = {"a0.1": 0.1, "a0.5": 0.5, "a1.0": 1.0}


def dirichlet_partition(y, n_clients, alpha, seed, min_size=10):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    for _ in range(100):
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx = rng.permutation(np.flatnonzero(y == c))
            cuts = (np.cumsum(rng.dirichlet([alpha] * n_clients))[:-1] * len(idx)).astype(int)
            for p, chunk in zip(parts, np.split(idx, cuts)):
                p.append(chunk)
        out = [np.sort(np.concatenate(p)).astype(np.int64) for p in parts]
        if min(len(p) for p in out) >= min_size:
            return out
    raise RuntimeError(f"no partition with min_size={min_size} after 100 attempts")


def iid_partition(y, n_clients, seed):
    idx = np.random.default_rng(seed).permutation(len(y))
    return [np.sort(p).astype(np.int64) for p in np.array_split(idx, n_clients)]


def partition_path(data_dir, scheme, seed, n_clients):
    return Path(data_dir) / "partitions" / f"{scheme}_n{n_clients}_s{seed}.npz"


def make(y, scheme, n_clients, seed):
    if scheme == "iid":
        return iid_partition(y, n_clients, seed)
    return dirichlet_partition(y, n_clients, ALPHAS[scheme], seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    y = window_labels(load_split("train", a.data)[1])
    for scheme in ["iid", *ALPHAS]:
        for seed in a.seeds:
            parts = make(y, scheme, a.clients, seed)
            p = partition_path(a.data, scheme, seed, a.clients)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, **{f"c{i}": q for i, q in enumerate(parts)})
            print(scheme, f"n{a.clients} s{seed}", "sizes", [len(q) for q in parts], "min", min(map(len, parts)))
