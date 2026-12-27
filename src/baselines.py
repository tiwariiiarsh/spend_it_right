"""Step 2: baseline scores on the tuning data.  Run: python src/baselines.py"""
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import bootstrap_gain, coverage, mae


def same_format_pred(posts, window=10, min_age_days=7):
    """log ratio of the median of the latest same-format posts to the usual result."""
    pred = pd.Series(0.0, index=posts.index)
    gap = np.timedelta64(min_age_days, "D")
    for _, g in posts.groupby("channel_id"):
        g = g.sort_values(["published_at", "video_id"])
        times = g["published_at"].to_numpy()
        views, short, usual = g["views"].to_numpy(), g["is_short"].to_numpy(), g["usual"].to_numpy()
        allowed = np.searchsorted(times, times - gap, side="right")
        for i, (row, k) in enumerate(zip(g.index, allowed)):
            same = views[:k][short[:k] == short[i]][-window:]
            if len(same) and not np.isnan(usual[i]):
                pred[row] = np.log((np.median(same) + 1) / (usual[i] + 1))
    return pred


def main():
    posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
    posts["published_at"] = pd.to_datetime(posts["published_at"], utc=True).dt.tz_localize(None)
    posts["same"] = same_format_pred(posts)

    seen = posts[(posts.scorable == 1) & (posts.is_unseen == 0)]
    train, tune = seen[seen.split == "train"], seen[seen.split == "tune"]
    low, high = np.quantile(train.y, [0.1, 0.9])
    gain, lo, hi = bootstrap_gain(tune.y, 0.0, tune.same, tune.channel_id)

    result = f"""# Baselines on tuning data
Rows: train {len(train)}, tune {len(tune)}

| Method | Error (MAE) |
| --- | --- |
| Usual result (official) | {mae(tune.y, 0.0):.4f} |
| Same-format median (our extra) | {mae(tune.y, tune.same):.4f} |

Same-format gain over usual result: {gain:.4f} (95% interval {lo:.4f} to {hi:.4f})

Baseline 80% range: {low:.3f} to {high:.3f}
Coverage on tuning: {coverage(tune.y, low, high):.1%}, width {high - low:.3f}
"""
    Path("reports/baselines.md").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
