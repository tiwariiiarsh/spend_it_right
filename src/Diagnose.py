import sys
from pathlib import Path
for f in ("", "planner", "intel", "auditor", "trend"):
    sys.path.insert(0, str(Path("src") / f))
import joblib
import pandas as pd
from backtest import BUDGET, earned
from plan import candidates, load, optimise

posts, creators = load()
saved = joblib.load("models/intel.joblib")
rows = []
for day in pd.date_range("2026-08-07", periods=5, freq="7D"):
    full = candidates(posts, creators, day, saved)
    usual = candidates(posts, creators, day, saved, use_intel=False, use_trend=False, ids=list(full.index))
    a = optimise(full, BUDGET)
    b = optimise(usual, BUDGET, use_auditor=False, use_trend=False)
    for c in set(a[a > 0].index) | set(b[b > 0].index):
        n, m = int(a.get(c, 0)), int(b.get(c, 0))
        if n == m:
            continue
        r = full.loc[c]
        rows.append({"date": day.date(), "creator": r.channel_title, "full posts": n, "simple posts": m,
                     "trust": r.trust, "predicted": int(r.expected), "usual": int(usual.loc[c].expected),
                     "views gained": earned(posts, pd.Series({c: n}), day) - earned(posts, pd.Series({c: m}), day)})
out = pd.DataFrame(rows).sort_values("views gained")
out.to_csv("reports/diagnose.csv", index=False)
print(out.head(10).to_string(index=False))
print("Net difference:", out["views gained"].sum())