import copy

import numpy as np
import torch

from fliot.models import MLP
from fliot.train import evaluate, train_local


def test_mu_zero_equals_plain_training():
    X, y = torch.randn(512, 39), torch.randint(0, 8, (512,))
    a, b = MLP(), MLP(); b.load_state_dict(a.state_dict())
    train_local(a, X, y, epochs=1, mu=0.0, seed=0)
    train_local(b, X, y, epochs=1, mu=0.0, seed=0)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_large_mu_keeps_weights_closer():
    X, y = torch.randn(512, 39), torch.randint(0, 8, (512,))
    base = MLP(); w0 = [p.detach().clone() for p in base.parameters()]
    dist = lambda m: sum(((p - q) ** 2).sum().item() for p, q in zip(m.parameters(), w0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    train_local(a, X, y, epochs=2, mu=0.0, seed=0); train_local(b, X, y, epochs=2, mu=10.0, seed=0)
    assert dist(b) < dist(a)


def test_single_class_client_trains():
    X, y = torch.randn(64, 39), torch.zeros(64, dtype=torch.long)
    assert np.isfinite(train_local(MLP(), X, y, epochs=1))


def test_evaluate_keys_and_range():
    r = evaluate(MLP(), torch.randn(100, 39), torch.randint(0, 8, (100,)))
    assert set(r) == {"loss", "accuracy", "macro_f1"} and 0 <= r["macro_f1"] <= 1
