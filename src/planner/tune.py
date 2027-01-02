"""Choose risk, trend boost and trust thresholds on dates BEFORE the tuning period."""
import json
from pathlib import Path

import joblib
import pandas as pd

import plan
from backtest import BUDGET, earned

posts, creators = plan.load()
saved = joblib.load("models/intel.joblib")
posts = posts[posts.is_unseen == 0]          # settings are never chosen on unseen creators
start = posts[posts.split == "tune"].published_at.min().normalize() - pd.Timedelta(weeks=8)
days = pd.date_range(start, periods=5, freq="7D")
tables = [(d, plan.candidates(posts, creators, d, saved)) for d in days]
rows = []
for risk in (0.0, 0.2, 0.5):
    for bonus in (0.0, 0.1, 0.5):
        for low, medium in ((0.95, 0.85), (0.98, 0.93)):
            plan.TUNED.update(low=low, medium=medium)
            total = 0
            for day, t in tables:
                t = t.assign(trust=plan.trust_of(t.suspicion))
                total += earned(posts, plan.optimise(t, BUDGET, risk=risk, bonus=bonus), day)
            rows.append({"risk": risk, "trend": bonus, "low": low, "medium": medium, "views": total})
table = pd.DataFrame(rows).sort_values("views", ascending=False, kind="stable")
table.to_csv("reports/tuning_grid.csv", index=False)
best = {k: float(table.iloc[0][k]) for k in ("risk", "trend", "low", "medium")}
Path("reports/tuned.json").write_text(json.dumps(best))
print(table.head(5).to_string(index=False))
