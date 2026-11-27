import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.app import Context
from flwr.clientapp import ClientApp
from flwr.serverapp import ServerApp
from flwr.simulation import run_simulation

from fliot import client_app, server_app
from fliot.data import F, T
from fliot.models import build_model
from fliot.train import set_seed

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("processed")
    rng = np.random.default_rng(0)
    for split, per_class in (("train", 40), ("val", 5), ("test", 5)):
        y = np.repeat(np.arange(8), per_class)
        X = rng.normal(size=(len(y), T, F)).astype(np.float32) + y[:, None, None]
        np.savez(d / f"{split}.npz", X=X, y_rows=np.repeat(y[:, None], T, 1).astype(np.int64))
    subprocess.run([sys.executable, "-m", "fliot.partition", "--data", str(d), "--clients", "3",
                    "--seeds", "0"], check=True, capture_output=True)
    return d


def run_sim(data, out, clients, rounds, strategy, mu=0.0, min_clients=None):
    # run_simulation passes no run config, so inject pyproject defaults + overrides into the contexts
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"]
    cfg.update({"num-server-rounds": rounds, "local-epochs": 1, "strategy": strategy, "mu": mu,
                "num-clients": clients, "min-clients": min_clients or clients,
                "data-dir": str(data), "out-dir": str(out)})
    sapp, capp = ServerApp(), ClientApp()

    @sapp.main()
    def _main(grid, context):
        context.run_config.update(cfg)
        server_app.main(grid, context)

    @capp.train()
    def _train(msg, context):  # client run_config is read-only, so pass a filled-in copy
        ctx = Context(context.run_id, context.node_id, context.node_config, context.state, cfg)
        return client_app.train(msg, ctx)

    run_simulation(server_app=sapp, client_app=capp, num_supernodes=clients,
                   backend_config={"client_resources": {"num_cpus": 1},
                                   "init_args": {"num_cpus": clients}})


def changed_from_init(run_dir):
    # all-failing rounds would leave the seeded initial model unchanged
    sd = torch.load(run_dir / "model.pt")
    set_seed(0)
    init = build_model("mlp").state_dict()
    return any(not torch.equal(sd[k], init[k]) for k in init)


def test_sim_writes_metrics(tiny_data, tmp_path):
    run_sim(tiny_data, tmp_path, clients=3, rounds=2, strategy="fedprox", mu=0.01)
    run_dir = tmp_path / "fedprox_mlp_a0.1_mu0.01_s0"
    m = pd.read_csv(run_dir / "metrics.csv")
    assert set(m["round"]) >= {1, 2} and set(m["split"]) == {"val", "test"}
    assert len(m) == 4  # R4: round 0 writes no rows
    assert (run_dir / "config.json").exists() and changed_from_init(run_dir)


def test_sim_survives_failing_client(tiny_data, tmp_path, monkeypatch):
    monkeypatch.setenv("FLIOT_FAIL_PARTITION", "2")  # this client raises in fit
    run_sim(tiny_data, tmp_path, clients=3, rounds=2, strategy="fedavg", min_clients=2)
    assert changed_from_init(next(tmp_path.glob("fedavg_*")))  # surviving clients were aggregated
