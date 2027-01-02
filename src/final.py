"""Every official test in one place.

python src/final.py          practice run on TUNING data (safe)
python src/final.py --final  real test; only after the Day 12 code freeze
"""
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path[:0] = [str(SRC / d) for d in ("intel", "auditor", "trend", "planner")] + [str(SRC)]
from assistant import USAGE, ask_llm, llm_ready                    # noqa: E402
from backtest import BUDGET, earned, most_followed                 # noqa: E402
from features import build                                         # noqa: E402
from inject import delete_third, spike, swap_last_five, topics     # noqa: E402
from metrics import bootstrap_gain, coverage, mae                  # noqa: E402
from plan import WINDOW, candidates, load, optimise                # noqa: E402
from prepare import add_usual                                      # noqa: E402
from train import add_text, predict                                # noqa: E402

FINAL = "--final" in sys.argv
TAG = "final" if FINAL else "practice"


def all_posts():
    posts, creators = load()
    if FINAL:
        test = pd.read_csv("data/processed/posts_test_LOCKED.csv.gz", low_memory=False)
        test["published_at"] = pd.to_datetime(test.published_at, utc=True).dt.tz_localize(None)
        posts = pd.concat([posts, test], ignore_index=True)
    return posts.sort_values(["channel_id", "published_at", "video_id"]), creators


def intel_test(posts, saved):
    """Later posts, unseen creators and unseen with three posts."""
    a = saved["A"]
    split = "test" if FINAL else "tune"
    base_lo, base_hi = np.quantile(
        posts[(posts.split == "train") & (posts.is_unseen == 0)].y.dropna(), [0.1, 0.9])
    out, preds = [], {}
    groups = [("later posts", None, 0), ("unseen creators", None, 1), ("unseen, 3 posts", 3, 1)]
    if not FINAL:            # unseen creators stay untouched until the final run
        groups = [("later posts", None, 0), ("seen, 3 posts", 3, 0)]
    for name, history, unseen in groups:
        x = build(posts, max_history=history)
        x = x[(x.split == split) & (x.is_unseen == unseen)]
        if not FINAL:   # skip the half used for early stopping
            x = x[x.published_at >= pd.Timestamp("2026-09-04")]
        x = add_text(x, saved["vectorizer"], saved["svd"])
        p = predict(a["models"], x, a["cols"])
        low, high, y = p[:, 0] - a["margin"], p[:, 2] + a["margin"], x.y.to_numpy()
        fmt = x.same_format.fillna(0).to_numpy()
        if unseen:      # chosen by cross-validation on held-out SEEN creators
            p[:, 1] = (p[:, 1] + fmt) / 2
        gain = bootstrap_gain(y, 0.0, p[:, 1], x.channel_id)
        out.append({"group": name, "posts": len(x), "usual_error": mae(y, 0), "model_error": mae(y, p[:, 1]),
                    "same_format_error": mae(y, fmt), "gain_low": gain[1], "gain_high": gain[2],
                    "coverage": coverage(y, low, high), "width": float(np.mean(high - low)),
                    "baseline_coverage": coverage(y, base_lo, base_hi), "baseline_width": base_hi - base_lo})
        if history is None:
            preds.update(zip(x.video_id, p[:, 1]))
    return pd.DataFrame(out), preds


def llm_test(preds, creator_of):
    """200 posts in the final run; answers are saved for publishing."""
    if not llm_ready():
        return "LLM baseline NOT run: set LLM_BASE_URL and LLM_MODEL."
    import subprocess
    subprocess.run([sys.executable, "src/llm_prompts.py"] + (["--final"] if FINAL else []), check=True)
    name = "final" if FINAL else "practice"
    rows = [json.loads(line) for line in open(f"reports/llm_prompts_{name}.jsonl", encoding="utf-8")]
    if not FINAL:
        rows = rows[:20]
    scored = []
    for r in rows:
        answer = ask_llm("You predict YouTube views. Reply with one integer only.", r["prompt"])
        m = re.search(r"\d[\d,]*", answer or "")
        if m and r["video_id"] in preds:
            y = np.log((int(m.group().replace(",", "")) + 1) / (r["usual"] + 1))
            scored.append({**r, "answer": answer, "llm_y": y, "model_y": preds[r["video_id"]]})
    pd.DataFrame(scored).to_csv(f"reports/llm_answers_{TAG}.csv", index=False)
    if not scored:
        return "LLM baseline failed: no usable answers."
    s = pd.DataFrame(scored)
    lines = [f"LLM baseline: {len(s)} of {len(rows)} posts answered"
             + ("" if len(s) == len(rows) else " (INCOMPLETE: run again, answers are cached)")]
    for label, part in [("seen", s[s.unseen == 0]), ("unseen", s[s.unseen == 1])]:
        if len(part):
            g = bootstrap_gain(part.actual_y, part.llm_y.to_numpy(), part.model_y.to_numpy(),
                               part.video_id.map(creator_of))
            lines.append(f"  {label}: LLM error {mae(part.actual_y, part.llm_y):.3f}, our model "
                         f"{mae(part.actual_y, part.model_y):.3f}, gain interval {g[1]:.3f} to {g[2]:.3f}")
    return "\n".join(lines)


def altered(posts, eligible, day, seed=7):
    """Appendix: alter 20% of eligible creators using only posts before the date."""
    rng = np.random.default_rng(seed)
    past, future = posts[posts.published_at < day], posts[posts.published_at >= day]
    histories = {c: h for c, h in past.groupby("channel_id")}
    topic = topics(past)
    chosen = rng.choice(sorted(eligible), round(len(eligible) * 0.2), replace=False)
    for i, c in enumerate(chosen):
        h = histories[c]
        if i % 3 == 0:
            h = spike(h, rng)
        elif i % 3 == 1:
            h = delete_third(h, rng)
        else:
            donors = [d for d in histories if d not in chosen and len(histories[d]) >= 10
                      and topic[d] not in (topic[c], "mixed")]
            h = swap_last_five(h, histories[donors[rng.integers(len(donors))]], rng)
        histories[c] = add_usual(h.drop(columns=["usual", "y"]), 10, 7)
    return pd.concat([*histories.values(), future], ignore_index=True), set(chosen)


def plan_test(posts, creators, saved, days=None):
    if days is None:
        days = pd.date_range("2026-10-02" if FINAL else "2026-08-07", periods=5, freq="7D")
    rows = []
    for day in days:
        full = candidates(posts, creators, day, saved)
        usual = candidates(posts, creators, day, saved, use_intel=False, use_trend=False, ids=list(full.index))
        plans = {
            "Full system": optimise(full, BUDGET),
            "Baseline: most followed": most_followed(full),
            "Baseline: usual-result planner": optimise(usual, BUDGET, use_auditor=False, use_trend=False),
            "Removed: Influencer Intel": optimise(usual.assign(trend_share=full.trend_share), BUDGET),
            "Removed: Trend Scout": optimise(full.assign(trend_share=0.0), BUDGET, use_trend=False),
            "Removed: Auditor": optimise(full, BUDGET, use_auditor=False),
        }
        for name, bought in plans.items():
            rows.append({"date": str(day.date()), "plan": name, "views": earned(posts, bought, day)})

        bad_posts, bad = altered(posts, list(full.index), day)
        table = candidates(bad_posts, creators, day, saved, ids=list(full.index))
        for name, use in [("Altered data, with Auditor", True), ("Altered data, without Auditor", False)]:
            bought = optimise(table, BUDGET, use_auditor=use)
            bought[bought.index.isin(bad)] = 0            # money to altered creators earns zero
            rows.append({"date": str(day.date()), "plan": name, "views": earned(posts, bought, day)})
        print("done", day.date(), flush=True)
    out = pd.DataFrame(rows).pivot(index="plan", columns="date", values="views")
    out["total"] = out.sum(axis=1)
    return out.sort_values("total", ascending=False)


def main():
    posts, creators = all_posts()
    saved = joblib.load("models/intel.joblib")
    print(f"=== {TAG.upper()} RUN ===")
    intel, preds = intel_test(posts, saved)
    print(intel.round(3).to_string(index=False))
    intel.to_csv(f"reports/{TAG}_intel.csv", index=False)
    note = llm_test(preds, dict(zip(posts.video_id, posts.channel_id)))
    print(note)
    plans = plan_test(posts if FINAL else posts[posts.is_unseen == 0], creators, saved)
    plans.to_csv(f"reports/{TAG}_plans.csv")
    print((plans / 1e6).round(2).to_string(), "\n(views in millions)")
    print(f"LLM calls {USAGE['calls']}, tokens {USAGE['tokens']}")


if __name__ == "__main__":
    main()
