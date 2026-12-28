import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "auditor"))
from detect import gap_score, spike_score  # noqa: E402
from inject import delete_third, spike     # noqa: E402


def history():
    return pd.DataFrame({"published_at": pd.date_range("2026-01-01", periods=60, freq="5D"),
                         "views": 100, "likes": 5, "is_short": 0})


def test_planted_spike_is_seen():
    h = history()
    assert spike_score(spike(h, np.random.default_rng(1))) > spike_score(h) + 1


def test_planted_gap_is_seen():
    h = history()
    s, e = h.published_at.min(), h.published_at.max()
    assert gap_score(delete_third(h, np.random.default_rng(1)), s, e) > 0.3
