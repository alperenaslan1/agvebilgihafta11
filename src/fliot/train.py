import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_local(model, X, y, epochs: int, lr: float = 0.05, momentum: float = 0.9,
                batch_size: int = 256, mu: float = 0.0, seed: int = 0) -> float:
    set_seed(seed)
    model.train()
    params = list(model.parameters())
    w0 = [p.detach().clone() for p in params]
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    total, n = 0.0, 0
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            if mu > 0:
                loss = loss + mu / 2 * sum(((p - q) ** 2).sum() for p, q in zip(params, w0))
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, X, y, batch_size: int = 4096) -> dict:
    model.eval()
    logits = torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])
    loss = nn.functional.cross_entropy(logits, y).item()
    pred = logits.argmax(1).numpy()
    yn = y.numpy()
    return {
        "loss": loss,
        "accuracy": float((pred == yn).mean()),
        "macro_f1": float(f1_score(yn, pred, average="macro", labels=list(range(8)), zero_division=0)),
    }
