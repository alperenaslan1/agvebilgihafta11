import numpy as np
import torch
from torch import nn

from fliot.data import CLASSES, F, T

C = len(CLASSES)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(F, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, C),
        )

    def forward(self, x):
        return self.net(x)


class GRUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(F, 64, batch_first=True)
        self.fc = nn.Linear(64, C)

    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1])


def build_model(name: str) -> nn.Module:
    if name == "mlp":
        return MLP()
    if name == "gru":
        return GRUNet()
    raise ValueError(f"unknown model: {name!r}")


def as_model_input(X: np.ndarray, y_rows: np.ndarray, name: str):
    if name == "mlp":
        X, y = X.reshape(-1, F), y_rows.reshape(-1)
    elif name == "gru":
        y = y_rows[:, -1]
    else:
        raise ValueError(f"unknown model: {name!r}")
    return torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)


def get_weights(model: nn.Module) -> list[np.ndarray]:
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_weights(model: nn.Module, weights: list[np.ndarray]) -> None:
    keys = model.state_dict().keys()
    model.load_state_dict({k: torch.as_tensor(w) for k, w in zip(keys, weights)}, strict=True)
