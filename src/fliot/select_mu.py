import argparse
import json
from pathlib import Path

import pandas as pd


def select_mu(results_dir: Path) -> float:
    """Pick mu with the best last-round VAL macro-F1 (never test); write mu_star.json."""
    results_dir = Path(results_dir)
    cands = {}
    for d in results_dir.glob("fedprox_mlp_a0.1_mu*_s0"):
        df = pd.read_csv(d / "metrics.csv")
        val = df[df["split"] == "val"]
        cands[float(d.name.split("_mu")[1].rsplit("_s", 1)[0])] = float(
            val.loc[val["round"].idxmax(), "macro_f1"])
    if not cands:
        raise FileNotFoundError(f"no fedprox_mlp_a0.1_mu*_s0 runs in {results_dir}")
    best = max(cands, key=cands.get)
    (results_dir / "mu_star.json").write_text(json.dumps(
        {"mu_star": best, "candidates": {str(m): v for m, v in cands.items()}}, indent=2))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    print(select_mu(Path(ap.parse_args().results)))
