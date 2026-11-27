"""Flower ClientApp: local training on this node's partition (FedAvg / FedProx)."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fliot.data import load_split
from fliot.models import as_model_input, build_model
from fliot.partition import partition_path
from fliot.train import train_local

app = ClientApp()


@lru_cache(maxsize=None)
def _partition(data_dir: str, scheme: str, seed: int, n_clients: int, pid: int, model: str):
    idx = np.load(partition_path(Path(data_dir), scheme, seed, n_clients))[f"c{pid}"]
    X, y_rows = load_split("train", Path(data_dir))
    return as_model_input(X[idx], y_rows[idx], model)


@app.train()
def train(msg: Message, context: Context) -> Message:
    torch.set_num_threads(1)  # many clients share the CPU in simulation
    rc, cfg = context.run_config, msg.content["config"]
    pid = int(context.node_config["partition-id"])
    if os.environ.get("FLIOT_FAIL_PARTITION") == str(pid):  # test hook: simulate a crashing client
        raise RuntimeError(f"FLIOT_FAIL_PARTITION: partition {pid} fails on purpose")
    X, y = _partition(rc["data-dir"], rc["scheme"], rc["seed"], rc["num-clients"], pid, rc["model"])
    model = build_model(rc["model"])
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    loss = train_local(model, X, y, epochs=rc["local-epochs"],
                       mu=float(cfg.get("proximal-mu", 0.0)),
                       seed=rc["seed"] * 100000 + cfg["server-round"] * 100 + pid)
    metrics = MetricRecord({"train_loss": loss, "num-examples": len(y)})
    return Message(RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics}),
                   reply_to=msg)
