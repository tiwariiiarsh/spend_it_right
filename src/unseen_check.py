"""Practice 'unseen creator' test. Never touches your real unseen creators."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src/intel").resolve()))
import numpy as np
import pandas as pd
from features import HISTORY, POST, build
from metrics import bootstrap_gain, mae
from train import TEXT, add_text, fit, fit_text, predict

posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
posts["published_at"] = pd.to_datetime(posts.published_at, utc=True).dt.tz_localize(None)
full = build(posts)
full = full[full.is_unseen == 0]
half = pd.Timestamp("2026-09-04")
ids = np.sort(full.channel_id.unique())
for seed in (1, 2, 3):
    held = np.random.default_rng(seed).choice(ids, len(ids) // 10, replace=False)
    seen = full[~full.channel_id.isin(held)]
    train = seen[seen.split == "train"]
    stop = seen[(seen.split == "tune") & (seen.published_at < half)]
    test = full[full.channel_id.isin(held) & (full.split == "tune") & (full.published_at >= half)]
    vec, svd = fit_text(train.title)
    train, stop, test = (add_text(f, vec, svd) for f in (train, stop, test))
    cols = HISTORY + POST + TEXT
    p = predict(fit(train, stop, cols), test, cols)
    g, a, b = bootstrap_gain(test.y, 0.0, p[:, 1], test.channel_id)
    print(f"group {seed}: {len(test)} posts, model {mae(test.y, p[:, 1]):.4f}, "
          f"usual {mae(test.y, 0):.4f}, gain interval {a:.4f} to {b:.4f}")