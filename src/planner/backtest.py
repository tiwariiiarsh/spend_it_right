"""Compare plans on five tuning-period dates.  Run: python src/planner/backtest.py"""
from pathlib import Path

import joblib
import pandas as pd

from plan import WINDOW, candidates, load, optimise

BUDGET = 1_000_000


def most_followed(table):
    """Appendix baseline: one post each from most followed, then repeat."""
    order = table.sort_values("subscriber_count", ascending=False)
    bought = pd.Series(0, index=table.index)
    left = BUDGET
    for _ in range(3):
        for c, r in order.iterrows():
            price = r.price_per_post
            new_big = (bought[c] == 0 and r.subscriber_count >= 1_000_000 and
                       ((bought > 0) & (table.subscriber_count >= 1_000_000)).sum() >= 2)
            if price > left or (bought[c] + 1) * price > 0.35 * BUDGET or new_big:
                continue
            bought[c] += 1
            left -= price
    return bought


def earned(posts, bought, day):
    """Views of the bought posts published in the next 28 days."""
    nxt = posts[(posts.published_at >= day) & (posts.published_at < day + WINDOW)]
    return sum(int(nxt[nxt.channel_id == c].views.head(n).sum()) for c, n in bought.items() if n)


def main():
    posts, creators = load()
    saved = joblib.load("models/intel.joblib")
    rows = []
    for day in pd.date_range("2026-08-07", periods=5, freq="7D"):
        full = candidates(posts, creators, day, saved)
        usual = candidates(posts, creators, day, saved, use_intel=False, use_trend=False)
        no_trend = full.assign(trend_share=0.0)
        plans = {
            "Full system": optimise(full, BUDGET),
            "Most followed (baseline)": most_followed(full),
            "Usual result planner (baseline)": optimise(usual, BUDGET, use_auditor=False,
                                                        use_trend=False),
            "Without Influencer Intel": optimise(
                usual.assign(trend_share=full.trend_share), BUDGET),
            "Without Trend Scout": optimise(no_trend, BUDGET, use_trend=False),
            "Without Auditor": optimise(full, BUDGET, use_auditor=False),
        }
        rows += [{"date": str(day.date()), "plan": k, "views": earned(posts, v, day)}
                 for k, v in plans.items()]
        print("done", day.date())

    table = pd.DataFrame(rows).pivot(index="plan", columns="date", values="views")
    table["total"] = table.sum(axis=1)
    table = table.sort_values("total", ascending=False)
    table.to_csv("reports/plan_backtest.csv")
    print((table / 1e6).round(2).to_string(), "\n(views in millions)")


if __name__ == "__main__":
    main()
