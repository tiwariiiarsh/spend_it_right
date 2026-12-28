import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "planner"))
from plan import optimise  # noqa: E402


def test_limits_are_respected():
    n = 12
    table = pd.DataFrame({
        "expected": range(1000, 1000 + n), "low": 100, "chance": [[0.9, 0.8, 0.7]] * n,
        "trend_share": 0.0, "trust": "high", "price_per_post": [300000] * 4 + [40000] * 8,
        "subscriber_count": [2_000_000] * 4 + [100_000] * 8})
    table.loc[0:3, "expected"] = 10**6
    bought = optimise(table, 1_000_000)
    spend = bought * table.price_per_post
    assert spend.sum() <= 1_000_000 and spend.max() <= 350_000
    assert (bought > 0).sum() >= 4 and bought.max() <= 3
    assert (bought[:4] > 0).sum() <= 2
