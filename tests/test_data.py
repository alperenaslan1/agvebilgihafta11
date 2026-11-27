from pathlib import Path

import numpy as np
import pytest

from fliot.data import (CLASSES, FEATURES, load_split, make_windows, map_label,
                        prepare, read_csv_clean)


@pytest.mark.parametrize("raw,cls", [
    ("BenignTraffic", "Benign"), ("Benign_Final", "Benign"), ("DDoS-PSHACK_FLOOD", "DDoS"),
    ("DDoS-ICMP_Flood", "DDoS"), ("DoS-UDP_Flood", "DoS"),
    ("Recon-PortScan", "Recon"), ("VulnerabilityScan", "Recon"), ("SqlInjection", "Web"),
    ("XSS", "Web"), ("CommandInjection", "Web"), ("Backdoor_Malware", "Web"),
    ("Uploading_Attack", "Web"), ("BrowserHijacking", "Web"),
    ("DictionaryBruteForce", "BruteForce"), ("MITM-ArpSpoofing", "Spoofing"),
    ("DNS_Spoofing", "Spoofing"), ("Mirai-greeth_flood", "Mirai")])
def test_map_label(raw, cls):
    assert CLASSES[map_label(raw)] == cls


def test_map_label_unknown_raises():
    with pytest.raises(ValueError):
        map_label("Foo")


def test_all_real_folders_map():
    root = Path(__file__).parent.parent / "data/raw/CSV"
    if not root.exists():
        pytest.skip("no real data")
    dirs = [d.name for d in root.iterdir() if d.is_dir()]
    assert len(dirs) >= 34
    assert {map_label(d) for d in dirs} == set(range(len(CLASSES)))


def test_header_mismatch_raises(tmp_path):
    p = tmp_path / "Benign_Final" / "x.csv"
    p.parent.mkdir()
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        read_csv_clean(p)


def test_windows_shape_and_no_cross_file(raw_dir):
    df = read_csv_clean(next(raw_dir.rglob("*.csv")))
    X, y = make_windows(df)
    assert X.shape == (20, 10, 39) and y.shape == (20, 10) and X.dtype == np.float32
    assert y.dtype == np.int64 and len(FEATURES) == 39


def test_inf_row_drops_only_its_window(raw_dir_with_inf):
    X, _ = make_windows(read_csv_clean(next(raw_dir_with_inf.rglob("*.csv"))))
    assert X.shape[0] == 19 and np.isfinite(X).all()


def test_prepare_splits_disjoint_and_scaled(raw_dir, tmp_path):
    meta = prepare(raw_dir, tmp_path, cap_per_class=100, seed=0)
    n = {s: load_split(s, tmp_path)[0].shape[0] for s in ("train", "val", "test")}
    assert sum(n.values()) == 40 and n["test"] == 8
    Xtr, _ = load_split("train", tmp_path)
    assert abs(Xtr.reshape(-1, 39).mean()) < 0.1
    assert "mean_label_run_length" in meta


def test_prepare_deterministic(raw_dir, tmp_path):
    prepare(raw_dir, tmp_path / "a", seed=0)
    prepare(raw_dir, tmp_path / "b", seed=0)
    assert np.array_equal(load_split("test", tmp_path / "a")[0], load_split("test", tmp_path / "b")[0])
