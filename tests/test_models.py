import numpy as np
import pytest
import torch

from fliot.data import F, T
from fliot.models import build_model, as_model_input, get_weights, set_weights


def test_mlp_output_shape():
    assert build_model("mlp")(torch.randn(32, F)).shape == (32, 8)


def test_gru_output_shape():
    assert build_model("gru")(torch.randn(32, T, F)).shape == (32, 8)


def test_as_model_input_mlp_flattens():
    X = np.random.rand(4, T, F).astype(np.float32)
    y = np.arange(40).reshape(4, T) % 8
    Xt, yt = as_model_input(X, y, "mlp")
    assert Xt.shape == (40, F) and yt.shape == (40,)
    assert Xt.dtype == torch.float32 and yt.dtype == torch.int64


def test_as_model_input_gru_last_label():
    X = np.random.rand(4, T, F).astype(np.float32)
    y = np.arange(40).reshape(4, T) % 8
    Xt, yt = as_model_input(X, y, "gru")
    assert Xt.shape == (4, T, F) and yt.tolist() == y[:, -1].tolist()


@pytest.mark.parametrize("name,shape", [("mlp", (5, F)), ("gru", (5, T, F))])
def test_weights_roundtrip(name, shape):
    m, m2 = build_model(name).eval(), build_model(name).eval()
    x = torch.randn(*shape)
    set_weights(m2, get_weights(m))
    assert torch.equal(m(x), m2(x))


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("cnn")
