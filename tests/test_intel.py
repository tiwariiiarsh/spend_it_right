import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "intel"))
from features import HISTORY, build  # noqa: E402


def sample(last_views):
    n = 14
    dates = list(pd.date_range("2026-01-01", periods=n - 2, freq="10D"))
    dates += [dates[-1] + pd.Timedelta(days=20), dates[-1] + pd.Timedelta(days=22)]
    return pd.DataFrame({
        "channel_id": "a", "video_id": [f"v{i:02d}" for i in range(n)], "published_at": dates,
        "views": [100] * (n - 2) + last_views, "likes": 1, "comments": 1, "is_short": 0,
        "seconds": 60, "title": "x", "split": "train", "is_unseen": 0,
        "scorable": 1, "usual": 100.0, "y": 0.0}).assign(
        scorable=[0] * 10 + [1] * (n - 10))


def test_no_leak_from_current_or_recent_views():
    a = build(sample([100, 100])).iloc[-1]
    b = build(sample([10**7, 10**7])).iloc[-1]   # current post and one 2 days older
    assert all(a[c] == b[c] or (pd.isna(a[c]) and pd.isna(b[c])) for c in HISTORY)


def test_three_post_history():
    assert build(sample([100, 100]), max_history=3).n_hist.max() == 3
