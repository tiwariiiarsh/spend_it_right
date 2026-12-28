"""Step 6: build a spending plan.
Run: python src/planner/plan.py --budget 1000000 --date 2026-10-02
Needs models/intel.joblib (python src/intel/train.py).
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / d) for d in ("intel", "auditor", "trend")] + [str(SRC)]
from features import build                                  # noqa: E402
from report import findings                                 # noqa: E402
from scout import explode, forecast, terms, topic_table     # noqa: E402

RISK = 0.2          # penalty on (expected - low); tune on development dates
TREND_BONUS = 0.1   # largest boost for a creator posting on rising topics
WINDOW = pd.Timedelta(days=28)


def load():
    posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
    posts["published_at"] = pd.to_datetime(posts.published_at, utc=True).dt.tz_localize(None)
    creators = pd.read_csv("data/raw/creators.csv").set_index("channel_id")
    return posts.sort_values(["channel_id", "published_at", "video_id"]), creators


def publish_chance(times, day):
    """Share of earlier 28-day windows with at least 1, 2 and 3 posts."""
    counts = [((times >= day - (i + 1) * WINDOW) & (times < day - i * WINDOW)).sum()
              for i in range(6) if day - (i + 1) * WINDOW >= times.min()]
    return [(sum(c >= k for c in counts) + 1) / (len(counts) + 2) for k in (1, 2, 3)]


def predictions(past, day, saved):
    """Model B's low, middle and high views for each creator's next post."""
    dummy = past.groupby("channel_id").tail(1).copy()
    usual = past[past.published_at <= day - pd.Timedelta(days=7)].groupby("channel_id").views
    dummy["usual"] = dummy.channel_id.map(usual.apply(lambda v: v.tail(10).median()))
    dummy["published_at"], dummy["video_id"], dummy["y"] = day, "~next", 0.0
    dummy["scorable"] = 1
    history = past.assign(scorable=0)
    both = pd.concat([history, dummy.dropna(subset=["usual"])], ignore_index=True)
    x = build(both).set_index("channel_id")

    b = saved["B"]
    q = np.column_stack([b["models"][a].predict(x[b["cols"]]) for a in (0.1, 0.5, 0.9)])
    q.sort(axis=1)
    q[:, 0] -= b["margin"]
    q[:, 2] += b["margin"]
    usual_views = np.expm1(x.usual_log.to_numpy())[:, None]
    views = np.maximum((usual_views + 1) * np.exp(q) - 1, 0)
    return pd.DataFrame(views, index=x.index, columns=["low", "mid", "high"])


def candidates(posts, creators, day, saved, use_intel=True, use_trend=True):
    """Creators who fit the brief and posted 3+ times in the last 28 days."""
    past = posts[posts.published_at < day]
    audit = findings(past, day).set_index("channel_id")
    recent = past[past.published_at >= day - WINDOW]
    active = recent.groupby("channel_id").size()
    ids = [c for c in audit.index if audit.fits[c] and active.get(c, 0) >= 3]

    table = predictions(past, day, saved)
    table = table.loc[table.index.intersection(ids)]
    if not use_intel:                     # usual result with the baseline range
        train = past[(past.split == "train") & (past.is_unseen == 0)].y.dropna()
        lo, hi = np.quantile(train, [0.1, 0.9])
        usual = past[past.published_at <= day - pd.Timedelta(days=7)].groupby("channel_id").views
        base = usual.apply(lambda v: v.tail(10).median()).reindex(table.index)
        table["low"], table["mid"], table["high"] = base * np.exp(lo), base, base * np.exp(hi)

    table["expected"] = 0.3 * table.low + 0.4 * table.mid + 0.3 * table.high
    table["trend_share"] = 0.0
    if use_trend:
        train = past[past.is_unseen == 0]
        topics = topic_table(train)
        rising = set(forecast(explode(train, topics), train, topics, day).topic.head(10))
        share = recent.title.map(lambda t: bool(terms(t) & rising)).groupby(recent.channel_id).mean()
        table["trend_share"] = share.reindex(table.index).fillna(0)
    chance = {c: publish_chance(h.published_at, day) for c, h in past.groupby("channel_id")
              if c in table.index}
    table["chance"] = pd.Series(chance)
    table = table.join(creators[["channel_title", "subscriber_count", "price_per_post"]])
    return table.join(audit[["trust", "reason"]])


def optimise(table, budget, risk=RISK, use_auditor=True, use_trend=True):
    """Integer programme: one 0/1 variable per creator and post number."""
    value, cost, owner, number = [], [], [], []
    for i, r in enumerate(table.itertuples()):
        cap = 3
        if use_auditor:
            cap = {"high": 3, "medium": 1, "low": 0}[r.trust]
        for k in range(cap):
            worth = r.expected - risk * (r.expected - r.low)
            boost = 1 + TREND_BONUS * r.trend_share if use_trend else 1
            value.append(r.chance[k] * worth * boost)
            cost.append(r.price_per_post)
            owner.append(i)
            number.append(k)
    value, cost, owner = np.array(value), np.array(cost, float), np.array(owner)
    number = np.array(number)

    first = (number == 0).astype(float)
    big = first * (table.subscriber_count.to_numpy()[owner] >= 1_000_000)
    rows = [LinearConstraint(cost, 0, budget), LinearConstraint(first, 4, np.inf),
            LinearConstraint(big, 0, 2)]
    for i in np.unique(owner):
        mine = np.flatnonzero(owner == i)
        row = np.zeros(len(value))
        row[mine] = cost[mine]
        rows.append(LinearConstraint(row, 0, 0.35 * budget))
        for a, b in zip(mine, mine[1:]):          # no 2nd post without the 1st
            order = np.zeros(len(value))
            order[b], order[a] = 1, -1
            rows.append(LinearConstraint(order, -1, 0))
    res = milp(-value, constraints=rows, integrality=np.ones(len(value)), bounds=Bounds(0, 1),
               options={"time_limit": 30, "mip_rel_gap": 1e-4})
    if res.x is None:
        raise ValueError("No plan satisfies the limits for this budget.")
    chosen = np.round(res.x).astype(int)
    return pd.Series(np.bincount(owner, chosen, len(table)).astype(int), index=table.index)


def describe(table, posts_bought, use_auditor=True):
    plan = table.assign(posts=posts_bought)
    plan = plan[plan.posts > 0].copy()
    plan["amount"] = plan.posts * plan.price_per_post
    for name in ("low", "expected", "high"):
        plan[f"{name}_per_post"] = plan[name].round().astype(int)
    plan["chance_all_published"] = [r.chance[r.posts - 1] for r in plan.itertuples()]
    cols = ["channel_title", "posts", "amount", "low_per_post", "expected_per_post",
            "high_per_post", "chance_all_published", "trust", "reason", "trend_share"]
    return plan[cols].sort_values("amount", ascending=False).round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1_000_000)
    ap.add_argument("--date", default="2026-10-02")
    a = ap.parse_args()
    posts, creators = load()
    saved = joblib.load("models/intel.joblib")
    table = candidates(posts, creators, pd.Timestamp(a.date), saved)
    plan = describe(table, optimise(table, a.budget))
    plan.to_csv("reports/plan.csv")

    # strong candidates the auditor blocked or limited
    open_plan = optimise(table, a.budget, use_auditor=False)
    blocked = table[(open_plan > 0) & (table.trust != "high")]
    blocked[["channel_title", "trust", "reason"]].assign(
        posts_without_auditor=open_plan[blocked.index]).to_csv("reports/disagreements.csv")

    print(plan.drop(columns=["reason", "trend_share"]).to_string(index=False))
    print(f"\nCandidates {len(table)}, creators backed {len(plan)}, "
          f"spent {plan.amount.sum():,} of {a.budget:,}")
    print(f"Auditor blocked or limited {len(blocked)} creators that would otherwise be bought")


if __name__ == "__main__":
    main()
