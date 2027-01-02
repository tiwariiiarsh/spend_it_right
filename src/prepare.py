"""Step 1: clean the raw data, split it and write the data note.

Run from the project root:  python src/prepare.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DURATION = re.compile(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?")


def to_seconds(text):
    """Convert YouTube's ISO duration (for example PT1H9M11S) to seconds."""
    match = DURATION.fullmatch(str(text))
    if not match:
        return 0
    d, h, m, s = (int(x or 0) for x in match.groups())
    return d * 86400 + h * 3600 + m * 60 + s


def split_dates(snapshot):
    """Count back 30 days from collection, then 8 weeks test and 8 weeks tuning."""
    end = pd.Timestamp(snapshot, tz="UTC") - pd.Timedelta(days=30)
    test_start = end - pd.Timedelta(weeks=8)
    tune_start = test_start - pd.Timedelta(weeks=8)
    return tune_start, test_start, end


def pick_unseen(channel_ids, fraction, seed):
    """Random 10% of creators. Sorting first makes file order irrelevant."""
    ids = sorted(channel_ids)
    n = round(len(ids) * fraction)
    return sorted(np.random.default_rng(seed).choice(ids, n, replace=False).tolist())


def clean(posts):
    posts = posts.copy()
    posts["published_at"] = pd.to_datetime(posts["published_at"], utc=True)
    posts["seconds"] = posts["duration"].map(to_seconds)
    bad = (posts["views"] <= 0) | (posts["seconds"] <= 0)
    out = posts[~bad].drop_duplicates("video_id").copy()
    out["title"] = out["title"].fillna("")
    out[["description", "tags"]] = out[["description", "tags"]].fillna("")
    return out, int(bad.sum())


def add_usual(posts, window, min_age_days):
    """usual = median views of the latest `window` posts that are at least
    `min_age_days` older than this post. y = log((views+1)/(usual+1))."""
    posts = posts.sort_values(["channel_id", "published_at", "video_id"]).reset_index(drop=True)
    usual = np.full(len(posts), np.nan)
    gap = np.timedelta64(min_age_days, "D")
    for _, group in posts.groupby("channel_id", sort=False):
        times = group["published_at"].dt.tz_localize(None).to_numpy()
        views = group["views"].to_numpy()
        allowed = np.searchsorted(times, times - gap, side="right")
        for row, k in zip(group.index, allowed):
            if k >= window:
                usual[row] = np.median(views[k - window:k])
    posts["usual"] = usual
    posts["y"] = np.log((posts["views"] + 1) / (posts["usual"] + 1))
    return posts


def assign_split(published, tune_start, test_start, end):
    return np.select(
        [published < tune_start, published < test_start, published < end],
        ["train", "tune", "test"],
        default="recent",
    )


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    raw, out_dir, rep = (Path(cfg["paths"][k]) for k in ("raw", "processed", "reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)

    creators = pd.read_csv(raw / "creators.csv")
    raw_posts = pd.read_csv(raw / "posts.csv", low_memory=False)
    posts, removed = clean(raw_posts)

    tune_start, test_start, end = split_dates(cfg["snapshot_date"])
    unseen = pick_unseen(creators["channel_id"], cfg["unseen_fraction"], cfg["seed"])

    posts = add_usual(posts, cfg["usual_window"], cfg["min_age_days"])
    posts["split"] = assign_split(posts["published_at"], tune_start, test_start, end)
    posts["is_short"] = (posts["seconds"] <= cfg["short_max_seconds"]).astype(int)
    posts["is_unseen"] = posts["channel_id"].isin(unseen).astype(int)
    posts["scorable"] = posts["usual"].notna().astype(int)

    # Test rows live in their own file so they are not opened by accident.
    posts[posts["split"] != "test"].to_csv(out_dir / "posts_dev.csv.gz", index=False)
    posts[posts["split"] == "test"].to_csv(out_dir / "posts_test_LOCKED.csv.gz", index=False)
    pd.Series(unseen, name="channel_id").to_csv(rep / "unseen_creators.csv", index=False)

    counts = posts.groupby("split").agg(
        posts=("video_id", "size"), scorable=("scorable", "sum"),
        creators=("channel_id", "nunique"))
    counts = counts.reindex(["train", "tune", "test", "recent"])
    table = "\n".join(f"| {name} | {r.posts} | {r.scorable} | {r.creators} |"
                      for name, r in counts.iterrows())
    bands = "\n".join(f"| {b} | {n} |" for b, n in creators["price_band"].value_counts().items())
    at_cap = int((creators["post_count"] >= 300).sum())
    day = pd.Timedelta(days=1)

    note = f"""# Data note

## Source
- Platform: YouTube
- Collection method: TO FILL (API name, how channels were chosen, filters used)
- Licence / terms: TO FILL (terms that apply, mentor's answer on storage and derived metrics)
- Collected on: {cfg['snapshot_date']}
- Posts published: {posts.published_at.min().date()} to {posts.published_at.max().date()}

## Size
- Creators: {len(creators)}
- Posts: {len(raw_posts)} raw, {len(posts)} after cleaning ({removed} removed for zero views or duration)

| Price band | Creators |
| --- | --- |
{bands}

## Split (result measure: views)
- Train: before {tune_start.date()}
- Tune: {tune_start.date()} to {(test_start - day).date()}
- Final test: {test_start.date()} to {(end - day).date()}
- Recent, not scored: from {end.date()}
- Random seed: {cfg['seed']}
- Unseen creators: {len(unseen)} (see unseen_creators.csv)

| Split | Posts | Scorable | Creators |
| --- | --- | --- | --- |
{table}

## Known gaps
- Gaming and technology creators only.
- At most 300 posts per creator; {at_cap} creators are at that limit.
- Views and follower counts were read once, on the collection date.
- Older posts have had longer to collect views than newer ones.
- Titles and descriptions may have been edited after publishing.
- A Short is approximated as a video of {cfg['short_max_seconds']} seconds or less.
"""
    (rep / "data_note.md").write_text(note, encoding="utf-8")
    print(counts.to_string())
    print(f"removed={removed} unseen={len(unseen)}")


if __name__ == "__main__":
    main()
