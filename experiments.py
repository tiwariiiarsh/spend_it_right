"""Practice experiments on tuning data. Changes no project file and never opens the test file.

Run from the project root:
  python experiments.py reasons    # why were four creators marked low?  (quick)
  python experiments.py unseen     # which model handles new creators best?
  python experiments.py planner    # low trust 0 or 1 post?  which risk?
"""
import sys
from pathlib import Path

sys.path.insert(0, "src")
for folder in ("intel", "auditor", "trend", "planner"):
    sys.path.insert(0, str(Path("src") / folder))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from backtest import BUDGET, earned
from features import HISTORY, POST, build
from final import altered
from metrics import mae
from plan import TUNED, candidates, load, optimise
from report import findings
from train import QUANTILES, SEED, TEXT, add_text, fit_text, predict

BASE = dict(num_leaves=31, min_data_in_leaf=200, lambda_l2=5.0)
SIMPLE = dict(num_leaves=7, min_data_in_leaf=1000, lambda_l2=20.0)


def reasons(posts, creators):
    names = ["Tech 6t7", "KS Tech 7849", "Zx 09", "TGV SAIF"]
    ids = creators[creators.channel_title.isin(names)].channel_title
    for day in pd.date_range("2026-08-14", "2026-09-04", freq="7D"):
        f = findings(posts[posts.published_at < day], day).set_index("channel_id")
        f = f.reindex(ids.index).assign(creator=ids)
        print(f"\n{day.date()}\n" + f[["creator", "suspicion", "reason"]].to_string(index=False))


def median_model(train, stop, cols, extra):
    params = dict(objective="quantile", alpha=QUANTILES[1], metric="quantile", learning_rate=0.02,
                  feature_fraction=0.8, seed=SEED, deterministic=True, force_row_wise=True,
                  verbose=-1, **extra)
    return lgb.train(params, lgb.Dataset(train[cols], train.target), 3000,
                     valid_sets=[lgb.Dataset(stop[cols], stop.target)],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def unseen(posts):
    full, three = build(posts), build(posts, max_history=3)
    full, three = full[full.is_unseen == 0], three[three.is_unseen == 0]
    half = pd.Timestamp("2026-09-04")
    ids = np.sort(full.channel_id.unique())
    rows = []
    for seed in (1, 2, 3):
        held = np.random.default_rng(seed).choice(ids, len(ids) // 10, replace=False)
        seen = full[~full.channel_id.isin(held)]
        train = seen[seen.split == "train"]
        train3 = three[(three.split == "train") & ~three.channel_id.isin(held)]
        train3 = train3.sample(frac=0.3, random_state=SEED)      # same mix as train.py
        stop = seen[(seen.split == "tune") & (seen.published_at < half)]
        later = lambda f: f[(f.split == "tune") & (f.published_at >= half)]
        groups = {"new": later(full[full.channel_id.isin(held)]),
                  "new_3posts": later(three[three.channel_id.isin(held)]),
                  "seen": later(seen)}
        vec, svd = fit_text(train.title)
        train_all = add_text(pd.concat([train, train3], ignore_index=True), vec, svd)
        stop = add_text(stop, vec, svd)
        groups = {k: add_text(v, vec, svd) for k, v in groups.items()}
        for name, cols, extra in [("current", HISTORY + POST + TEXT, BASE),
                                  ("no text", HISTORY + POST, BASE),
                                  ("simple", HISTORY + POST + TEXT, SIMPLE),
                                  ("simple, no text", HISTORY + POST, SIMPLE)]:
            model = median_model(train_all, stop, cols, extra)
            for group, frame in groups.items():
                p = model.predict(frame[cols]) + (frame.anchor_log - frame.usual_log).to_numpy()
                for keep in (1.0, 0.75):                        # 0.75 = pull towards usual
                    rows.append({"variant": name + (", shrunk" if keep < 1 else ""), "group": group,
                                 "seed": seed, "error": mae(frame.y, keep * p)})
        for group, frame in groups.items():
            rows.append({"variant": "usual result", "group": group, "seed": seed, "error": mae(frame.y, 0)})
        print("done group", seed, flush=True)

    out = pd.DataFrame(rows).pivot_table(index="variant", columns=["group", "seed"], values="error")
    out.to_csv("reports/experiment_unseen.csv")
    mean = out.T.groupby(level="group").mean().T
    base = out.loc["current"]
    mean["beats current (of 3 new)"] = (out["new"] < base["new"]).sum(axis=1)
    print("\nAverage error (lower is better)\n" + mean.sort_values("new").round(4).to_string())
    ok = mean[(mean["beats current (of 3 new)"] == 3) & (mean.seen <= mean.seen["current"] + 0.003)
              & (mean.new_3posts <= mean.new_3posts["current"])].drop(index="usual result", errors="ignore")
    print("\nVERDICT:", f"'{ok.new.idxmin()}' is safe to adopt" if len(ok) else "keep the current model")


def tables_for(posts, creators, saved, days, hidden, seeds=(1, 2)):
    """Clean and altered candidate tables. Unseen creators are left out of tuning."""
    out = []
    for day in days:
        full = candidates(posts, creators, day, saved)
        full = full[~full.index.isin(hidden)]
        out.append((day, "clean", posts, full, set()))
        for seed in seeds:
            bad_posts, bad = altered(posts, list(full.index), day, seed)
            table = candidates(bad_posts, creators, day, saved, ids=list(full.index))
            out.append((day, f"altered{seed}", posts, table, bad))
        print("ready", day.date(), flush=True)
    return out


def score(tables, low_posts, risk):
    rows = []
    for day, kind, posts, table, bad in tables:
        t = table
        if low_posts == 1:          # flagged "low" gets one post; no-history stays at zero
            flagged = (t.trust == "low") & t.suspicion.notna()
            t = t.assign(trust=t.trust.mask(flagged, "medium"))
        bought = optimise(t, BUDGET, risk=risk)
        bought[bought.index.isin(bad)] = 0
        rows.append({"date": day, "data": "clean" if kind == "clean" else "altered",
                     "views": earned(posts, bought, day) / 1e6})
    g = pd.DataFrame(rows).groupby(["data", "date"]).views.mean()
    return g


def planner(posts, creators):
    saved = joblib.load("models/intel.joblib")
    hidden = set(posts[posts.is_unseen == 1].channel_id)
    start = posts[posts.split == "tune"].published_at.min().normalize()
    choose = tables_for(posts, creators, saved, pd.date_range(start - pd.Timedelta(weeks=8), periods=5, freq="7D"), hidden)
    current = (0, TUNED["risk"])
    options = list(dict.fromkeys([current, (1, TUNED["risk"]), (0, 0.2), (1, 0.2), (0, 0.0), (1, 0.0)]))
    results = {o: score(choose, *o) for o in options}
    base = results[current]
    rows = []
    for (low, risk), g in results.items():
        rows.append({"low_posts": low, "risk": risk, "clean": g["clean"].sum(), "altered": g["altered"].sum(),
                     "clean_dates_won": int((g["clean"] > base["clean"]).sum())})
    table = pd.DataFrame(rows)
    table.to_csv("reports/experiment_planner.csv", index=False)
    print("\nJune-July dates (used to choose), views in millions\n" + table.round(2).to_string(index=False))
    b = table.iloc[0]
    ok = table[(table.clean > b.clean) & (table.altered >= b.altered) & (table.clean_dates_won >= 3)]
    if ok.empty:
        print("\nVERDICT: keep the current settings")
        return
    win = ok.loc[(ok.clean + ok.altered).idxmax()]
    pick = (int(win.low_posts), float(win.risk))
    print(f"\nPicked low_posts={pick[0]}, risk={pick[1]}. Checking once on August-September dates.")
    check = tables_for(posts, creators, saved, pd.date_range(start, periods=5, freq="7D"), hidden)
    for label, option in (("current", current), ("picked", pick)):
        g = score(check, *option)
        print(f"{label}: clean {g['clean'].sum():.2f}, altered {g['altered'].sum():.2f}")
    print("Adopt only if 'picked' is not worse on both lines.")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("reasons", "unseen", "planner"):
        sys.exit(__doc__)
    posts, creators = load()
    Path("reports").mkdir(exist_ok=True)
    if what == "reasons":
        reasons(posts, creators)
    elif what == "unseen":
        unseen(posts)
    else:
        planner(posts, creators)