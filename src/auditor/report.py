"""One finding per creator for the planner.  Run: python src/auditor/report.py
Uses only posts published before the plan date."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from detect import NAMES, fit_vectorizer, scores, suspicion  # noqa: E402
from evaluate import load                                    # noqa: E402
from fit import brief_fit                                    # noqa: E402

WHY = {"spike": "views jumped without matching likes",
       "gap": "long silence in posting",
       "shift": "recent titles differ from earlier ones"}


def findings(posts, plan_date):
    past = posts[posts.published_at < plan_date]
    cutoff = plan_date - pd.Timedelta(days=7)
    mature = past[past.published_at <= cutoff]
    vec = fit_vectorizer(mature.title.fillna(""))
    start = past.published_at.min()
    found = {c: scores(h, vec, start, cutoff)
             for c, h in mature.groupby("channel_id") if len(h) >= 20}
    reference = {n: np.sort([f[n] for f in found.values()]) for n in NAMES}
    fit = brief_fit(past, plan_date)

    rows = []
    for c, f in found.items():
        value, reason = suspicion(f, reference)
        trust = "low" if value >= 0.95 else "medium" if value >= 0.85 else "high"
        rows.append({"channel_id": c, "fits": bool(fit.fits.get(c, False)), "trust": trust,
                     "suspicion": round(float(value), 3),
                     "reason": "no unusual pattern" if trust == "high" else WHY[reason]})
    return pd.DataFrame(rows).sort_values("suspicion", ascending=False)


if __name__ == "__main__":
    table = findings(load(False), pd.Timestamp("2026-10-02"))
    table.to_csv("reports/auditor_findings.csv", index=False)
    print(table.groupby(["fits", "trust"]).size().to_string())
