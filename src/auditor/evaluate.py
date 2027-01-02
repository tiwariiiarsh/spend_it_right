"""Step 4 test.  Development: python src/auditor/evaluate.py
After the Day 12 freeze only:   python src/auditor/evaluate.py --final
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from detect import (NAMES, fit_vectorizer, jump_baseline, scores,  # noqa: E402
                    suspicion)
from inject import make_draw, topics                               # noqa: E402
from prepare import add_usual                                      # noqa: E402


def load(final):
    posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
    if final:
        test = pd.read_csv("data/processed/posts_test_LOCKED.csv.gz", low_memory=False)
        posts = pd.concat([posts, test], ignore_index=True)
    else:                                  # keep one unbroken period before the test
        posts = posts[posts.split.isin(["train", "tune"])]
    posts["published_at"] = pd.to_datetime(posts.published_at, utc=True).dt.tz_localize(None)
    return posts.sort_values(["channel_id", "published_at", "video_id"]).reset_index(drop=True)


def main():
    final = "--final" in sys.argv
    posts = load(final)
    if not final:
        posts = posts[posts.is_unseen == 0]  # the agent is built without unseen creators
    start, end = posts.published_at.min(), posts.published_at.max()
    histories = {c: h for c, h in posts.groupby("channel_id")}
    topic = topics(posts)
    vec = fit_vectorizer(posts[posts.split == "train"].title.fillna(""))

    real = [scores(h, vec, start, end) for h in histories.values() if len(h) >= 20]
    reference = {n: np.sort([r[n] for r in real]) for n in NAMES}

    rows = []
    check = "--check" in sys.argv          # fresh draws, never used for tuning
    seeds = range(1000, 1020) if final else range(100, 120) if check else range(20)
    for seed in seeds:
        draw, labels = make_draw(histories, topic, seed)
        ours, base = {}, {}
        for c, h in draw.items():
            ours[c] = suspicion(scores(h, vec, start, end), reference)[0]
            base[c] = jump_baseline(add_usual(h.drop(columns=["usual", "y"]), 10, 7))
        for method, s in [("Our auditor", ours), ("Largest jump", base)]:
            flagged = sorted(s, key=s.get, reverse=True)[:10]
            hit = [labels[c] for c in flagged if c in labels]
            rows.append({"method": method, "total": len(hit),
                         **{k: hit.count(k) for k in ("spike", "gap", "swap")}})

    table = pd.DataFrame(rows).groupby("method").mean()
    result = (f"# Campaign Auditor ({'final' if final else 'check' if check else 'development'} draws, average of 20)\n\n"
              "| Method | Total of 10 | Spike of 3 | Gap of 3 | Swap of 4 |\n"
              "| --- | --- | --- | --- | --- |\n")
    for name, r in table.iterrows():
        result += f"| {name} | {r.total:.2f} | {r.spike:.2f} | {r.gap:.2f} | {r.swap:.2f} |\n"
    Path(f"reports/auditor_{'final' if final else 'check' if check else 'dev'}.md").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
