import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepare import add_usual, pick_unseen, split_dates, to_seconds  # noqa: E402


def test_duration():
    assert to_seconds("PT1H9M11S") == 4151
    assert to_seconds("PT45S") == 45
    assert to_seconds("P0D") == 0


def test_split_dates():
    tune, test, end = split_dates("2026-12-27")
    assert str(tune.date()) == "2026-08-07"
    assert str(test.date()) == "2026-10-02"
    assert str(end.date()) == "2026-11-27"


def test_usual_ignores_posts_younger_than_7_days():
    dates = list(pd.date_range("2026-01-01", periods=10, tz="UTC"))
    dates += [pd.Timestamp("2026-02-01", tz="UTC"), pd.Timestamp("2026-02-03", tz="UTC")]
    posts = pd.DataFrame({"channel_id": "a", "video_id": [f"v{i:02d}" for i in range(12)],
                          "published_at": dates, "views": [100] * 10 + [10**6, 5]})
    out = add_usual(posts, window=10, min_age_days=7)
    assert out["usual"].iloc[-1] == 100  # the 2-day-old hit is not used
    assert np.isnan(out["usual"].iloc[5])


def test_unseen_is_repeatable():
    ids = [f"c{i}" for i in range(358)]
    assert pick_unseen(ids, 0.1, 42) == pick_unseen(ids[::-1], 0.1, 42)
    assert len(pick_unseen(ids, 0.1, 42)) == 36
