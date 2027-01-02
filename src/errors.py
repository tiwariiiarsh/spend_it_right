"""Where is Influencer Intel wrong?  Tuning data, seen creators only."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path[:0] = [str(SRC / "intel"), str(SRC)]
from features import build              # noqa: E402
from train import add_text, predict     # noqa: E402

posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
posts["published_at"] = pd.to_datetime(posts.published_at, utc=True).dt.tz_localize(None)
saved = joblib.load("models/intel.joblib")
x = build(posts)
x = x[(x.is_unseen == 0) & (x.split == "tune") & (x.published_at >= "2026-09-04")]
x = add_text(x, saved["vectorizer"], saved["svd"])
p = predict(saved["A"]["models"], x, saved["A"]["cols"])
bands = pd.read_csv("data/raw/creators.csv").set_index("channel_id").price_band
x = x.assign(model=np.abs(x.y - p[:, 1]), usual=np.abs(x.y), bias=p[:, 1] - x.y,
             format=np.where(x.is_short == 1, "Short", "long"), band=x.channel_id.map(bands))
out = []
for group in ("format", "band"):
    t = x.groupby(group)[["usual", "model", "bias"]].mean()
    t["posts"] = x.groupby(group).size()
    out.append(t.round(3).to_string())
text = "\n\n".join(out)
Path("reports/error_analysis.txt").write_text(text)
print(text)
