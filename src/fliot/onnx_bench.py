import argparse
import json
import os
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score

from fliot.data import F, T, load_split
from fliot.models import as_model_input, build_model


def export_onnx(model, name: str, path: Path) -> Path:
    model.eval()
    dummy = torch.zeros(1, F) if name == "mlp" else torch.zeros(1, T, F)
    # legacy exporter: stable for GRU + dynamic batch (torch 2.15 defaults to dynamo)
    with warnings.catch_warnings():  # GRU tracer noise
        warnings.simplefilter("ignore")
        torch.onnx.export(model, dummy, str(path), opset_version=17, input_names=["x"],
                          output_names=["logits"], dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
                          dynamo=False)
    return Path(path)


def _ort(path, threads=1):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def parity(model, onnx_path, X: np.ndarray) -> dict:
    model.eval()
    with torch.no_grad():
        ref = model(torch.as_tensor(X)).numpy()
    out = _ort(onnx_path).run(None, {"x": X})[0]
    return {"max_abs_diff": float(np.abs(ref - out).max()),
            "argmax_match": float((ref.argmax(1) == out.argmax(1)).mean())}


def quantize_int8(onnx_path) -> tuple[Path, int]:
    onnx_path = Path(onnx_path)
    q = onnx_path.with_name(onnx_path.stem + ".int8.onnx")
    quantize_dynamic(onnx_path, q, weight_type=QuantType.QInt8)
    n = sum(("Integer" in nd.op_type or "Quant" in nd.op_type) for nd in onnx.load(str(q)).graph.node)
    return q, n


def benchmark(runner, X, batch_sizes=(1, 32, 256), threads=(1, os.cpu_count()), warmup=50, iters=1000) -> list[dict]:
    """Time runner(np.ndarray)->np.ndarray. `threads` labels rows and sets torch threads;
    ORT thread count is fixed by the caller's session (call once per thread count)."""
    rows = []
    old = torch.get_num_threads()
    try:
        for t in threads:
            torch.set_num_threads(t)
            for b in batch_sizes:
                xb = np.ascontiguousarray(X[np.arange(b) % len(X)])
                for _ in range(warmup):
                    runner(xb)
                lat = np.empty(iters)
                for i in range(iters):
                    s = time.perf_counter(); runner(xb); lat[i] = (time.perf_counter() - s) * 1e3
                p50, p95, p99 = np.percentile(lat, [50, 95, 99])
                rows.append({"batch": b, "threads": t, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
                             "throughput_sps": b / (lat.mean() / 1e3)})
    finally:
        torch.set_num_threads(old)
    return rows


def _torch_runner(model):
    def run(x):
        with torch.no_grad():
            return model(torch.as_tensor(x)).numpy()
    return run


def _ort_runner(path, threads):
    s = _ort(path, threads)
    return lambda x: s.run(None, {"x": x})[0]


def _quality(runner, X, y, bs=1024):
    pred = np.concatenate([runner(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)])
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(8)), zero_division=0))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--batches", default="1,32,256")
    ap.add_argument("--threads", default=f"1,{os.cpu_count()}")
    a = ap.parse_args(argv)
    res = Path(a.results); out = res / "onnx"; out.mkdir(parents=True, exist_ok=True)
    mu_star = json.loads((res / "mu_star.json").read_text())["mu_star"]
    batches = [int(v) for v in a.batches.split(",")]
    threads = sorted({int(v) for v in a.threads.split(",")})
    Xw, yw = load_split("test", Path(a.data))
    cpu = platform.processor() or platform.machine()
    par, rows = {}, []
    for name in ("mlp", "gru"):
        Xt, yt = as_model_input(Xw, yw, name); Xn, yn = Xt.numpy(), yt.numpy()
        for strat, mu in (("fedavg", 0.0), ("fedprox", mu_star)):
            run_dir = res / f"{strat}_{name}_{a.scheme}_mu{mu}_s{a.seed}"
            model = build_model(name); model.load_state_dict(torch.load(run_dir / "model.pt")); model.eval()
            tag = f"{strat}_{name}"
            fp32 = export_onnx(model, name, out / f"{tag}.onnx")
            par[tag] = parity(model, fp32, Xn[:2048])
            int8, nq = quantize_int8(fp32)
            variants = {"torch_fp32": (None, 0, lambda t: _torch_runner(model)),
                        "onnx_fp32": (fp32, 0, lambda t: _ort_runner(fp32, t)),
                        "onnx_int8": (int8, nq, lambda t: _ort_runner(int8, t))}
            for variant, (path, nq_v, mk) in variants.items():
                size_kb = (path.stat().st_size if path else
                           sum(p.numel() * 4 for p in model.parameters())) / 1024
                for t in threads:
                    r = mk(t)
                    q = _quality(r, Xn, yn)
                    for row in benchmark(r, Xn, batches, (t,), a.warmup, a.iters):
                        rows.append({"variant": variant, "model": name, "strategy": strat, **row,
                                     "size_kb": size_kb, **q, "int8_quantized_ops": nq_v,
                                     "cpu": cpu, "ort_version": ort.__version__})
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "benchmark.csv", index=False)
    (out / "parity.json").write_text(json.dumps(par, indent=2))


if __name__ == "__main__":
    main()
