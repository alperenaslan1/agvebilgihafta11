import numpy as np
import pandas as pd
import pytest

from fliot.data import FEATURES


def _write(path, rng, inf_row=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rng.normal(5, 2, (200, len(FEATURES))), columns=FEATURES)
    if inf_row is not None:
        df.iloc[inf_row, 3] = np.inf
    df.to_csv(path, index=False)


@pytest.fixture
def raw_dir(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "raw"
    _write(root / "CSV/Benign_Final/a.pcap.csv", rng)
    _write(root / "CSV/DDoS-ICMP_Flood/b.pcap.csv", rng)
    return root


@pytest.fixture
def raw_dir_with_inf(tmp_path):
    root = tmp_path / "raw_inf"
    _write(root / "CSV/Benign_Final/a.pcap.csv", np.random.default_rng(1), inf_row=15)
    return root
