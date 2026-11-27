import csv
import json

from fliot.select_mu import select_mu


def _fake_run(root, mu, val_f1, test_f1):
    d = root / f"fedprox_mlp_a0.1_mu{mu}_s0"
    d.mkdir()
    with open(d / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "split", "loss", "accuracy", "macro_f1"])
        w.writerow([1, "val", 1, 0.5, 0.99])  # earlier round must be ignored
        w.writerow([2, "val", 1, 0.5, val_f1])
        w.writerow([2, "test", 1, 0.5, test_f1])


def test_select_mu_picks_val_not_test(tmp_path):
    _fake_run(tmp_path, 0.001, 0.50, 0.90)  # best test
    _fake_run(tmp_path, 0.01, 0.80, 0.60)  # best val
    _fake_run(tmp_path, 0.1, 0.70, 0.70)
    assert select_mu(tmp_path) == 0.01
    j = json.loads((tmp_path / "mu_star.json").read_text())
    assert j["mu_star"] == 0.01 and j["candidates"]["0.1"] == 0.70
