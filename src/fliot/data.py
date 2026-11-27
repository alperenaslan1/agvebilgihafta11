"""CICIoT2023 CSV -> windowed, scaled train/val/test npz."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
F = 39
T = 10
FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP",
    "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG", "Std",
    "Tot size", "IAT", "Number", "Variance",
]
assert len(FEATURES) == F

_WEB = {"SqlInjection", "XSS", "CommandInjection", "Backdoor_Malware",
        "Uploading_Attack", "BrowserHijacking"}


def map_label(raw: str) -> int:
    # DDoS must be tested before DoS
    if raw.startswith("Benign"):
        c = "Benign"
    elif raw.startswith("DDoS"):
        c = "DDoS"
    elif raw.startswith("DoS"):
        c = "DoS"
    elif raw.startswith("Recon") or raw == "VulnerabilityScan":
        c = "Recon"
    elif raw.startswith("Mirai"):
        c = "Mirai"
    elif raw.startswith("MITM") or raw == "DNS_Spoofing":
        c = "Spoofing"
    elif raw == "DictionaryBruteForce":
        c = "BruteForce"
    elif raw in _WEB:
        c = "Web"
    else:
        raise ValueError(f"unknown label folder: {raw!r}")
    return CLASSES.index(c)


def read_csv_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=np.float32)
    if list(df.columns) != FEATURES:
        raise ValueError(f"{path}: header does not match FEATURES")
    df["label"] = map_label(Path(path).parent.name)
    return df


def make_windows(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(df) // T
    X = df[FEATURES].to_numpy(np.float32)[: n * T].reshape(n, T, F)
    y = df["label"].to_numpy(np.int64)[: n * T].reshape(n, T)
    ok = np.isfinite(X).all(axis=(1, 2))
    return X[ok], y[ok]


def label_run_length(labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    if labels.size == 0:
        return 0.0
    return labels.size / (1 + int((labels[1:] != labels[:-1]).sum()))


def window_labels(y_rows: np.ndarray) -> np.ndarray:
    return y_rows[:, -1]


def prepare(raw_dir: Path, out_dir: Path, cap_per_class: int = 15000, seed: int = 0) -> dict:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    rng = np.random.default_rng(seed)
    files = sorted(raw_dir.rglob("*.csv"))
    per_class_files: dict[int, int] = {}
    for f in files:
        k = map_label(f.parent.name)
        per_class_files[k] = per_class_files.get(k, 0) + 1

    Xs: dict[int, list] = {}
    ys: dict[int, list] = {}
    file_labels, rows = [], []
    for f in files:
        df = read_csv_clean(f)
        rows.append(len(df))
        X, y = make_windows(df)
        k = int(df["label"].iloc[0]) if len(df) else map_label(f.parent.name)
        file_labels.append(np.full(len(X), k))
        keep = math.ceil(cap_per_class / per_class_files[k]) * 2
        if len(X) > keep:
            idx = rng.choice(len(X), keep, replace=False)
            X, y = X[idx], y[idx]
        Xs.setdefault(k, []).append(X)
        ys.setdefault(k, []).append(y)

    Xc, yc, counts = [], [], {}
    for k in sorted(Xs):
        X, y = np.concatenate(Xs[k]), np.concatenate(ys[k])
        if len(X) > cap_per_class:
            idx = rng.choice(len(X), cap_per_class, replace=False)
            X, y = X[idx], y[idx]
        Xc.append(X)
        yc.append(y)
        counts[CLASSES[k]] = len(X)
    X, y = np.concatenate(Xc), np.concatenate(yc)

    lab = window_labels(y)
    i_rest, i_te = train_test_split(np.arange(len(X)), test_size=0.2, stratify=lab, random_state=seed)
    i_tr, i_va = train_test_split(i_rest, test_size=0.125, stratify=lab[i_rest], random_state=seed)

    flat = X[i_tr].reshape(-1, F).astype(np.float64)
    mean, scale = flat.mean(0), flat.std(0)
    scale[scale == 0] = 1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, idx in (("train", i_tr), ("val", i_va), ("test", i_te)):
        Xs_ = ((X[idx] - mean) / scale).astype(np.float32)
        np.savez(out_dir / f"{name}.npz", X=Xs_, y_rows=y[idx])
    (out_dir / "scaler.json").write_text(json.dumps({"mean": mean.tolist(), "scale": scale.tolist()}))
    # each pcap file is single-label, so this is trivially ~ file length
    meta = {
        "class_counts": counts,
        "n_files": len(files),
        "mean_label_run_length": label_run_length(np.concatenate(file_labels)) if file_labels else 0.0,
        "rows_per_file": {"min": int(min(rows)), "mean": float(np.mean(rows)), "max": int(max(rows))},
        "split_sizes": {"train": len(i_tr), "val": len(i_va), "test": len(i_te)},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_split(split: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(Path(data_dir) / f"{split}.npz")
    return z["X"], z["y_rows"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    a = ap.parse_args()
    print(json.dumps(prepare(a.raw, a.out), indent=2))
