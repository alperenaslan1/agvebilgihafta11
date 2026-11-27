import argparse
import csv
import json
from pathlib import Path

import torch

from fliot.data import load_split
from fliot.models import as_model_input, build_model
from fliot.train import evaluate, set_seed, train_local


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "gru"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()

    set_seed(a.seed)
    model = build_model(a.model)
    data = {s: as_model_input(*load_split(s, Path(a.data)), a.model) for s in ("train", "val", "test")}
    out = Path(a.out) / f"central_{a.model}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "split", "loss", "accuracy", "macro_f1"])
        for ep in range(1, a.epochs + 1):
            # seed+ep: fresh shuffle per epoch (train_local reseeds at entry)
            train_local(model, *data["train"], epochs=1, lr=a.lr, momentum=a.momentum,
                        batch_size=a.batch_size, seed=a.seed * 1000 + ep)
            for s in ("val", "test"):
                r = evaluate(model, *data[s])
                w.writerow([ep, s, r["loss"], r["accuracy"], r["macro_f1"]])
                print(f"epoch {ep} {s} {r}", flush=True)
            f.flush()
    torch.save(model.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
