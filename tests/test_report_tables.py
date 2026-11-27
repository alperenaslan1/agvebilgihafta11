import json

import numpy as np
import pandas as pd

from fliot import report_tables as rt


def _run(root, name, f1_final, model="mlp", strategy="fedavg", scheme="iid", mu=0.0, seed=0, rounds=6):
    d = root / name
    d.mkdir()
    pd.DataFrame([{"round": r, "split": "test", "loss": 1, "accuracy": f1_final, "macro_f1": f1_final}
                  for r in range(1, rounds + 1)]).to_csv(d / "metrics.csv", index=False)
    (d / "config.json").write_text(json.dumps(
        {"model": model, "strategy": strategy, "mu": mu, "scheme": scheme, "seed": seed}))


def _fake(root, avg, prox, central=0.90, a01=(0.5, 0.6)):
    res = root / "results"
    res.mkdir()
    for m in ("mlp", "gru"):
        _run(res, f"fedavg_{m}_iid_mu0.0_s0", avg, model=m)
        _run(res, f"fedprox_{m}_iid_mu0.01_s0", prox, model=m, strategy="fedprox", mu=0.01)
        _run(res, f"fedavg_{m}_a0.1_mu0.0_s0", a01[0], model=m, scheme="a0.1")
        _run(res, f"fedprox_{m}_a0.1_mu0.01_s0", a01[1], model=m, strategy="fedprox", scheme="a0.1", mu=0.01)
        _run(res, f"central_{m}_s0", central, strategy="central", scheme="central")
    # central dirs have no config.json parse need; loader uses the name
    (res / "mu_star.json").write_text(json.dumps({"mu_star": 0.01, "candidates": {"0.01": 0.8}}))
    return res


def _row(df, sid):
    return df[df.id == sid].iloc[0]


def test_s1_pass_rule(tmp_path):
    res = _fake(tmp_path, 0.90, 0.915)
    assert _row(rt.scenario_table(res, tmp_path / "ev"), "S1").sonuc == "Geçti"
    (tmp_path / "b").mkdir()
    res = _fake(tmp_path / "b", 0.90, 0.93)
    assert _row(rt.scenario_table(res, tmp_path / "ev"), "S1").sonuc == "Kaldı"


def test_rounds_to_target():
    assert rt.rounds_to_target([0.5, 0.8, 0.96], 0.95) == 3
    assert rt.rounds_to_target([0.5, 0.8, 0.9], 0.95) is None


def test_missing_evidence_marked_not_run(tmp_path):
    res = _fake(tmp_path, 0.9, 0.9)
    ev = tmp_path / "ev"
    ev.mkdir()
    (ev / "s4.json").write_text(json.dumps({"id": "S4", "expected": "e", "actual": "a", "passed": True, "artifacts": []}))
    df = rt.scenario_table(res, ev)
    assert _row(df, "S5").sonuc == "Koşulmadı"
    assert _row(df, "S4").sonuc == "Geçti"
    assert _row(df, "S7").sonuc == "Koşulmadı"  # no onnx dir: must not crash
    assert _row(df, "S2").sonuc == "Hipotez tuttu"
    assert _row(df, "S3").sonuc == "Bilgi"


def test_main_writes_all_tables(tmp_path):
    res = _fake(tmp_path, 0.9, 0.91)
    onnx = res / "onnx"
    onnx.mkdir()
    rows = [{"variant": v, "model": m, "strategy": "fedavg", "batch": 1, "threads": 1, "p50_ms": 1, "p95_ms": 2,
             "p99_ms": 3, "throughput_sps": 10, "accuracy": 0.9, "macro_f1": f1, "size_kb": 5}
            for m in ("mlp",) for v, f1 in (("torch_fp32", 0.9), ("onnx_fp32", 0.9), ("onnx_int8", 0.895))]
    pd.DataFrame(rows).to_csv(onnx / "benchmark.csv", index=False)
    (onnx / "parity.json").write_text(json.dumps({"fedavg_mlp": {"max_abs_diff": 1e-6, "argmax_match": 1.0}}))
    data = tmp_path / "data"
    (data / "partitions").mkdir(parents=True)
    y = np.tile(np.arange(8), 10)
    np.savez(data / "train.npz", X=np.zeros((80, 10, 39), "float32"), y_rows=np.repeat(y[:, None], 10, 1))
    np.savez(data / "partitions" / "a0.1_n2_s0.npz", c0=np.arange(40), c1=np.arange(40, 80))
    out = tmp_path / "report"
    rt.main(["--results", str(res), "--evidence", str(tmp_path / "ev"), "--data", str(data), "--out", str(out)])
    for f in ("scenarios.md", "main_results.md", "mu_sweep.md", "onnx.md"):
        assert (out / "tables" / f).read_text(encoding="utf-8").strip()
    for f in ("curves_mlp_iid.png", "curves_gru_a0.1.png", "partition_heatmap_a0.1.png", "onnx_latency.png"):
        assert (out / "figures" / f).exists()
    assert _row(rt.scenario_table(res, tmp_path / "ev"), "S7").sonuc == "Geçti"


def test_main_empty_results_no_crash(tmp_path):
    (tmp_path / "results").mkdir()
    rt.main(["--results", str(tmp_path / "results"), "--evidence", str(tmp_path / "e"),
             "--data", str(tmp_path / "d"), "--out", str(tmp_path / "r")])
    assert "Koşulmadı" in (tmp_path / "r/tables/scenarios.md").read_text(encoding="utf-8")
