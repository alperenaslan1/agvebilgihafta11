"""Report tables (Turkish markdown) and figures from results/, evidence/, partitions."""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fliot.data import CLASSES, load_split, window_labels  # noqa: E402

NOT_RUN = "Koşulmadı"
SCENARIOS = {
    "S1": ("IID: FedAvg vs FedProx vs merkezi", "Üçü arasında macro-F1 farkı ≤ ~2 puan"),
    "S2": ("α=0.1 güçlü Non-IID", "FedAvg düşer; FedProx eşit veya daha iyi, daha kararlı (hipotez)"),
    "S3": ("μ duyarlılığı", "Çok büyük μ yakınsamayı yavaşlatır; orta μ en iyi"),
    "S4": ("Docker: 5 istemciden 2'si eğitim ortasında durdurulur", "Eğitim kalan istemcilerle sürer, hata vermez"),
    "S5": ("Yetkisiz / sertifikasız SuperNode", "Bağlantı reddedilir"),
    "S6": ("TLS açık vs kapalı pcap", "TLS kapalıyken HTTP/1.1 `POST /v1/fleet/` istekleri düz metin görünür; TLS'de görünmez"),
    "S7": ("ONNX parity + INT8", "FP32 birebir aynı; INT8 kaybı < 1 puan, gecikme düşer"),
    "S8": ("edge→inference tahmin isteği; edge→internet denemesi", "Tahmin döner (p95 ölçülür); internet erişimi başarısız"),
}


def rounds_to_target(f1s, target):
    """First 1-based round whose macro-F1 >= target, else None."""
    for i, v in enumerate(f1s):
        if v >= target:
            return i + 1
    return None


def load_runs(results: Path) -> pd.DataFrame:
    """One row per (run, round, split) with run meta; centralized runs have strategy='central'."""
    frames = []
    for d in sorted(Path(results).glob("*/")):
        if not (d / "metrics.csv").exists():
            continue
        df = pd.read_csv(d / "metrics.csv")
        if d.name.startswith("central_"):
            _, model, s = d.name.split("_")
            meta = dict(model=model, strategy="central", mu=0.0, scheme="central", seed=int(s[1:]))
        elif (d / "config.json").exists():
            c = json.loads((d / "config.json").read_text())
            meta = dict(model=c["model"], strategy=c["strategy"], mu=float(c["mu"]),
                        scheme=c["scheme"], seed=int(c["seed"]))
        else:
            continue
        frames.append(df.assign(run=d.name, **meta))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _mu_star(results: Path):
    p = Path(results) / "mu_star.json"
    return json.loads(p.read_text())["mu_star"] if p.exists() else None


def _per_run(runs: pd.DataFrame, mu_star) -> pd.DataFrame:
    """Per-run summary on test split: final acc/f1, std of last 5 rounds, and f1 series."""
    t = runs[runs.split == "test"]
    if mu_star is not None:  # keep only the chosen mu among fedprox runs (drops sweep extras)
        t = t[(t.strategy != "fedprox") | np.isclose(t.mu, mu_star)]
    rows = []
    for run, g in t.groupby("run"):
        g = g.sort_values("round")
        rows.append(dict(g.iloc[-1][["model", "strategy", "mu", "scheme", "seed"]],
                         acc=g.accuracy.iloc[-1], f1=g.macro_f1.iloc[-1],
                         std5=g.macro_f1.tail(5).std(ddof=0), series=g.macro_f1.tolist()))
    return pd.DataFrame(rows)


def _ms(x):
    return f"{np.mean(x):.4f} ± {np.std(x, ddof=0):.4f}"


def _central_f1(pr, model):
    c = pr[(pr.strategy == "central") & (pr.model == model)]
    return c.f1.mean() if len(c) else None


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out) + "\n"


def _s1(pr):
    diffs = []
    for model in pr.model.unique():
        m = {s: pr[(pr.model == model) & (pr.scheme == "iid") & (pr.strategy == s)].f1.mean()
             for s in ("fedavg", "fedprox")}
        c = _central_f1(pr, model)
        v = [x for x in (*m.values(), c) if x is not None and not np.isnan(x)]
        if len(v) == 3:
            diffs.append((model, max(v) - min(v)))
    if not diffs:
        return NOT_RUN, "IID/merkezi koşular eksik"
    worst = max(d for _, d in diffs)
    txt = ", ".join(f"{m}: {d:.4f}" for m, d in diffs)
    n = pr[pr.strategy == "fedavg"].groupby(["model", "scheme"]).seed.nunique().min()
    return ("Geçti" if worst <= 0.02 else "Kaldı"), f"En büyük macro-F1 farkı: {txt} (n={n} seed)"


def _s2(pr):
    parts, holds, worse = [], [], []
    for model in sorted(pr.model.unique()):
        a = pr[(pr.model == model) & (pr.scheme == "a0.1") & (pr.strategy == "fedavg")].set_index("seed")
        p = pr[(pr.model == model) & (pr.scheme == "a0.1") & (pr.strategy == "fedprox")].set_index("seed")
        if a.empty or p.empty:
            continue
        d = (p.f1 - a.f1).dropna()
        dm = d.mean() if len(d) else 0.0
        thr = max(d.std(ddof=0) if len(d) else 0.0, 0.005)  # gain must beat seed noise (floor for n=1)
        holds.append(dm > thr and p.std5.mean() <= a.std5.mean())
        worse.append(dm < -thr or (dm > thr and not holds[-1]))  # F1 gain without stability is not the hypothesis
        parts.append(f"{model}: Δ(fedprox−fedavg)={_ms(d) if len(d) else 'n/a'} (n={len(d)} seed); "
                     f"son5 std fedavg={a.std5.mean():.4f}, fedprox={p.std5.mean():.4f}")
    if len(holds) < pr.model.nunique() or not holds:
        return NOT_RUN, "a0.1 koşuları eksik"
    v = "Hipotez tuttu" if all(holds) else "Hipotez tutmadı" if any(worse) else "Fark gürültü içinde"
    return v, "; ".join(parts)


def _s3(results, runs):
    p = Path(results) / "mu_star.json"
    if not p.exists():
        return NOT_RUN, "mu_star.json yok"
    j = json.loads(p.read_text())
    cand = ", ".join(f"μ={k}: {v:.4f}" for k, v in j["candidates"].items())
    return "Bilgi", f"Val macro-F1: {cand}; seçilen μ*={j['mu_star']}"


def _s7(results):
    d = Path(results) / "onnx"
    if not (d / "benchmark.csv").exists() or not (d / "parity.json").exists():
        return NOT_RUN, "results/onnx eksik"
    par = json.loads((d / "parity.json").read_text())
    bm = pd.read_csv(d / "benchmark.csv")
    if not par or bm.empty:
        return NOT_RUN, "parity/benchmark boş"
    par_ok = all(v["max_abs_diff"] < 1e-4 and v["argmax_match"] == 1.0 for v in par.values())
    worst_par = max(v["max_abs_diff"] for v in par.values())
    big = bm[bm.batch >= 32] if (bm.batch >= 32).any() else bm  # latency compared at batch>=32
    drops, ratios, ok = [], [], par_ok
    for (model, strat), g in bm.groupby(["model", "strategy"]):
        f = g[g.variant == "onnx_fp32"].macro_f1.mean()
        q = g[g.variant == "onnx_int8"].macro_f1.mean()
        drops.append(f"{strat}_{model}: {f - q:.4f}")
        ok = ok and (f - q) < 0.01
        b = big[(big.model == model) & (big.strategy == strat)]
        r = b[b.variant == "onnx_int8"].p50_ms.median() / b[b.variant == "onnx_fp32"].p50_ms.median()
        ratios.append(f"{strat}_{model}: {r:.2f}")
        ok = ok and r < 1
    return ("Geçti" if ok else "Kaldı"), (f"max|Δlogit|={worst_par:.2e}; INT8 macro-F1 kaybı: {', '.join(drops)}; "
                                        f"INT8/FP32 p50 oranı: {', '.join(ratios)}")


def _evidence(evidence: Path, sid: str):
    p = Path(evidence) / f"{sid.lower()}.json"
    if not p.exists():
        return NOT_RUN, "kanıt dosyası yok", ""
    j = json.loads(p.read_text())
    actual = re.sub(r"\x1b\[[0-9;]*m", "", j["actual"])  # drop ANSI colours copied from flwr logs
    return ("Geçti" if j["passed"] else "Kaldı"), actual, ", ".join(j.get("artifacts", []))


def scenario_table(results: Path, evidence: Path) -> pd.DataFrame:
    runs = load_runs(results)
    pr = _per_run(runs, _mu_star(results)) if len(runs) else pd.DataFrame(columns=["model"])
    res = {}
    if len(pr):
        res["S1"] = (*_s1(pr), "metrics.csv, curves_*.png")
        res["S2"] = (*_s2(pr), "curves_*_a0.1.png, main_results.md")
    res["S3"] = (*_s3(results, runs), "mu_sweep.md")
    res["S7"] = (*_s7(results), "onnx.md, benchmark.csv")
    for sid in ("S4", "S5", "S6", "S8"):
        res[sid] = _evidence(evidence, sid)
    rows = []
    for sid, (name, exp) in SCENARIOS.items():
        r, act, kan = res.get(sid, (NOT_RUN, "girdi yok", ""))
        rows.append(dict(id=sid, senaryo=name, beklenen=exp, gerceklesen=act, sonuc=r, kanit=kan))
    return pd.DataFrame(rows)


def main_results(runs, mu_star) -> pd.DataFrame:
    pr = _per_run(runs, mu_star)
    rows = []
    for (model, strat, mu, scheme), g in pr.groupby(["model", "strategy", "mu", "scheme"]):
        c = _central_f1(pr, model)
        tgt = None
        if strat != "central" and c is not None:
            rt = [rounds_to_target(s, 0.95 * c) for s in g.series]
            tgt = f"{np.mean(rt):.1f}" if None not in rt else "—"
        rows.append({"model": model, "strateji": strat, "μ": mu, "şema": scheme, "n": len(g),
                     "test acc": _ms(g.acc), "test macro-F1": _ms(g.f1),
                     "son 5 tur std": f"{g.std5.mean():.4f}",
                     "hedefe tur": "—" if tgt is None else tgt})
    return pd.DataFrame(rows)


def mu_sweep(results: Path, runs) -> pd.DataFrame | None:
    p = Path(results) / "mu_star.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    rows = []
    for mu, v in j["candidates"].items():
        g = runs[(runs.strategy == "fedprox") & (runs.model == "mlp") & (runs.scheme == "a0.1")
                 & np.isclose(runs.mu, float(mu)) & (runs.seed == 0) & (runs.split == "test")]
        t = g.sort_values("round").macro_f1.iloc[-1] if len(g) else float("nan")
        rows.append({"μ": mu, "val macro-F1": f"{v:.4f}", "test macro-F1 (bilgi)": f"{t:.4f}",
                     "seçildi": "*" if float(mu) == j["mu_star"] else ""})
    return pd.DataFrame(rows)


def onnx_table(results: Path) -> pd.DataFrame | None:
    p = Path(results) / "onnx" / "benchmark.csv"
    if not p.exists():
        return None
    bm = pd.read_csv(p)
    cols = ["variant", "model", "strategy", "batch", "threads", "p50_ms", "p95_ms", "p99_ms",
            "throughput_sps", "accuracy", "macro_f1", "size_kb"]
    out = bm[[c for c in cols if c in bm]].copy()
    pj = Path(results) / "onnx" / "parity.json"
    if pj.exists():
        par = json.loads(pj.read_text())
        key = out.strategy + "_" + out.model
        out["parity max abs diff"] = [f"{par[k]['max_abs_diff']:.2e}" if k in par else "" for k in key]
    return out.round(4)


def _plot_curves(runs, mu_star, out: Path):
    t = runs[(runs.split == "test") & (runs.strategy != "central")]
    if mu_star is not None:
        t = t[(t.strategy != "fedprox") | np.isclose(t.mu, mu_star)]
    for (model, scheme), g in t.groupby(["model", "scheme"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for strat, gs in g.groupby("strategy"):
            piv = gs.pivot_table(index="round", columns="seed", values="macro_f1")
            m, s = piv.mean(axis=1), piv.std(axis=1, ddof=0)
            ax.plot(m.index, m, label=strat)
            ax.fill_between(m.index, m - s, m + s, alpha=0.2)
        c = runs[(runs.strategy == "central") & (runs.model == model) & (runs.split == "test")]
        if len(c):
            ax.axhline(c.sort_values("round").groupby("seed").macro_f1.last().mean(),
                       ls="--", c="gray", label="central")
        ax.set(xlabel="tur", ylabel="test macro-F1", title=f"{model} / {scheme}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"curves_{model}_{scheme}.png", dpi=130)
        plt.close(fig)


def _plot_heatmap(data: Path, out: Path):
    pdir = Path(data) / "partitions"
    cands = sorted(pdir.glob("a0.1_n*_s0.npz")) if pdir.exists() else []
    if not cands or not (Path(data) / "train.npz").exists():
        print("note: partition heatmap skipped (partition/train data missing)")
        return
    z = np.load(cands[0])
    y = window_labels(load_split("train", data)[1])
    n = len(z.files)
    mat = np.stack([np.bincount(y[z[f"c{i}"]], minlength=len(CLASSES)) for i in range(n)])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(mat, aspect="auto")
    ax.set(xticks=range(len(CLASSES)), yticks=range(n), xlabel="sınıf", ylabel="istemci",
           title="Bölümleme a0.1 (pencere sayısı)")
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out / "partition_heatmap_a0.1.png", dpi=130)
    plt.close(fig)


def _plot_onnx(tab, out: Path):
    g = tab[(tab.batch == 1) & (tab.threads == tab.threads.min())]
    if g.empty:
        return
    piv = g.assign(k=g.strategy + "_" + g.model).pivot_table(index="k", columns="variant", values="p95_ms")
    ax = piv.plot.bar(figsize=(6, 4), ylabel="p95 gecikme (ms), batch=1")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "onnx_latency.png", dpi=130)
    plt.close(ax.figure)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--evidence", type=Path, default=Path("evidence"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("report"))
    a = ap.parse_args(argv)
    tdir, fdir = a.out / "tables", a.out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    (tdir / "scenarios.md").write_text(_md(scenario_table(a.results, a.evidence)), encoding="utf-8")
    runs, ms = load_runs(a.results), _mu_star(a.results)
    if len(runs):
        mr = main_results(runs, ms)
        foot = ("\nHedefe tur: merkezi test macro-F1 ortalamasının %95'ine ilk ulaşılan tur, seed'ler "
                "üzerinden ortalama; herhangi bir seed hedefe ulaşmazsa \"—\".\n")
        (tdir / "main_results.md").write_text(_md(mr) + foot, encoding="utf-8")
        _plot_curves(runs, ms, fdir)
        sw = mu_sweep(a.results, runs)
        if sw is not None:
            (tdir / "mu_sweep.md").write_text(_md(sw), encoding="utf-8")
        else:
            print("note: mu_star.json missing, mu_sweep.md skipped")
    else:
        print("note: no runs under results/, main_results/mu_sweep/curves skipped")
    ot = onnx_table(a.results)
    if ot is not None:
        (tdir / "onnx.md").write_text(_md(ot), encoding="utf-8")
        _plot_onnx(ot, fdir)
    else:
        print("note: results/onnx missing, onnx table/figure skipped")
    _plot_heatmap(a.data, fdir)


if __name__ == "__main__":
    main()
