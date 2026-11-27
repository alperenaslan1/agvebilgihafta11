"""Flower ServerApp: FedAvg / FedProx with centralized val+test evaluation each round."""
import csv
import json
from pathlib import Path

import torch
from flwr.app import ArrayRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx

from fliot.data import load_split
from fliot.models import as_model_input, build_model
from fliot.train import evaluate, set_seed

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    rc = context.run_config
    name, strategy, mu, seed = rc["model"], rc["strategy"], float(rc["mu"]), rc["seed"]
    out = Path(rc["out-dir"]) / f"{strategy}_{name}_{rc['scheme']}_mu{mu}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    data = {s: as_model_input(*load_split(s, Path(rc["data-dir"])), name) for s in ("val", "test")}
    set_seed(seed)
    model = build_model(name)
    with open(out / "metrics.csv", "w", newline="") as f:
        csv.writer(f).writerow(["round", "split", "loss", "accuracy", "macro_f1"])

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        if server_round == 0:  # R4: initial model is not evaluated
            return None
        model.load_state_dict(arrays.to_torch_state_dict())
        res = {s: evaluate(model, *data[s]) for s in ("val", "test")}
        with open(out / "metrics.csv", "a", newline="") as f:
            w = csv.writer(f)
            for s, r in res.items():
                w.writerow([server_round, s, r["loss"], r["accuracy"], r["macro_f1"]])
        return MetricRecord(res[rc["eval-split"]])

    kw = dict(fraction_train=1.0, fraction_evaluate=0.0,
              min_train_nodes=rc["min-clients"], min_available_nodes=rc["min-clients"])
    if strategy == "fedavg":
        strat = FedAvg(**kw)
    elif strategy == "fedprox":
        strat = FedProx(proximal_mu=mu, **kw)
    else:
        raise ValueError(f"unknown strategy: {strategy!r}")
    # Message-API strategies drop error replies and aggregate the rest (accept_failures=True)
    result = strat.start(grid=grid, initial_arrays=ArrayRecord(model.state_dict()),
                         num_rounds=rc["num-server-rounds"], evaluate_fn=evaluate_fn)
    torch.save(result.arrays.to_torch_state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(dict(rc), indent=2))
