import json

import numpy as np
import onnxruntime as ort
import pytest
import torch

from fliot.models import build_model
from fliot.onnx_bench import benchmark, export_onnx, main, parity, quantize_int8


@pytest.mark.parametrize("name,shape", [("mlp", (5, 39)), ("gru", (5, 10, 39))])
def test_parity_random_model(name, shape, tmp_path):
    m = build_model(name).eval(); p = export_onnx(m, name, tmp_path / f"{name}.onnx")
    r = parity(m, p, np.random.randn(*shape).astype(np.float32))
    assert r["max_abs_diff"] < 1e-4 and r["argmax_match"] == 1.0


def test_dynamic_batch(tmp_path):
    p = export_onnx(build_model("gru").eval(), "gru", tmp_path / "g.onnx")
    s = ort.InferenceSession(str(p))
    assert s.run(None, {"x": np.zeros((7, 10, 39), np.float32)})[0].shape == (7, 8)


def test_int8_gru_does_not_crash(tmp_path):   # Review Focus 3
    p = export_onnx(build_model("gru").eval(), "gru", tmp_path / "g.onnx")
    q, n = quantize_int8(p); assert q.exists() and n >= 0


def test_benchmark_row_schema():
    rows = benchmark(lambda x: x, np.zeros((300, 39), np.float32), batch_sizes=(1,), threads=(1,), warmup=1, iters=5)
    assert {"p50_ms", "p95_ms", "throughput_sps"} <= set(rows[0])


def test_cli_end_to_end_fake_results(tmp_path):
    res, data = tmp_path / "results", tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    np.savez(data / "test.npz", X=rng.normal(size=(20, 10, 39)).astype(np.float32),
             y_rows=rng.integers(0, 8, (20, 10)))
    (res).mkdir()
    (res / "mu_star.json").write_text(json.dumps({"mu_star": 0.01}))
    for strat, mu in [("fedavg", 0.0), ("fedprox", 0.01)]:
        for name in ("mlp", "gru"):
            d = res / f"{strat}_{name}_a0.1_mu{mu}_s0"; d.mkdir()
            torch.save(build_model(name).state_dict(), d / "model.pt")
            (d / "config.json").write_text(json.dumps(
                {"model": name, "strategy": strat, "mu": mu, "scheme": "a0.1", "seed": 0}))
    main(["--results", str(res), "--scheme", "a0.1", "--seed", "0", "--data", str(data),
          "--warmup", "1", "--iters", "3", "--batches", "1,4", "--threads", "1"])
    out = res / "onnx"
    par = json.loads((out / "parity.json").read_text())
    assert len(par) == 4 and all(v["max_abs_diff"] < 1e-4 and v["argmax_match"] == 1.0 for v in par.values())
    import pandas as pd
    df = pd.read_csv(out / "benchmark.csv")
    assert set(df.variant) == {"torch_fp32", "onnx_fp32", "onnx_int8"} and len(df) == 4 * 3 * 2
    assert {"accuracy", "macro_f1", "size_kb", "int8_quantized_ops", "cpu", "ort_version"} <= set(df.columns)


def test_benchmark_restores_torch_threads():
    old = torch.get_num_threads()
    t = 1 if old != 1 else 2
    benchmark(lambda x: x, np.zeros((4, 39), np.float32), batch_sizes=(1,), threads=(t,), warmup=1, iters=2)
    assert torch.get_num_threads() == old
