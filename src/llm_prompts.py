"""Build the prompts for the language model baseline.

Practice run (tuning data):   python src/llm_prompts.py
After the Day 12 freeze only: python src/llm_prompts.py --final
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROMPT = """A YouTube creator's earlier posts had these view counts (oldest first):
{history}
Their usual result (median) is {usual}.
New post published on {date} with this title:
"{title}"
Predict the views of the new post. Reply with one integer only."""


def main():
    final = "--final" in sys.argv
    posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
    if final:
        test = pd.read_csv("data/processed/posts_test_LOCKED.csv.gz", low_memory=False)
        posts = pd.concat([posts, test], ignore_index=True)
    posts["published_at"] = pd.to_datetime(posts["published_at"], utc=True)
    posts = posts.sort_values(["channel_id", "published_at", "video_id"])
    history = {c: g for c, g in posts.groupby("channel_id")}

    pool = posts[(posts.split == ("test" if final else "tune")) & (posts.scorable == 1)]
    groups = [0, 1] if final else [0]   # unseen creators are used only in the final run
    picked = pd.concat([pool[pool.is_unseen == u].sample(100, random_state=42) for u in groups])

    out = Path("reports") / f"llm_prompts_{'final' if final else 'practice'}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in picked.itertuples():
            h = history[row.channel_id]
            cutoff = row.published_at - pd.Timedelta(days=7)
            last10 = [int(v) for v in h[h.published_at <= cutoff].views.tail(10)]
            assert np.isclose(np.median(last10), row.usual)
            f.write(json.dumps({
                "video_id": row.video_id, "unseen": int(row.is_unseen),
                "usual": float(row.usual), "actual_y": float(row.y),
                "prompt": PROMPT.format(history=last10, usual=int(row.usual),
                                        date=row.published_at.date(), title=row.title),
            }, ensure_ascii=False) + "\n")
    print(f"wrote {len(picked)} prompts to {out}")


if __name__ == "__main__":
    main()
