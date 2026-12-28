"""Brief fit for the gaming headset campaign.  Run: python src/auditor/fit.py

Option A: normal game combat (BGMI, Valorant) is allowed; adult and gore are not.
Uses only posts published before the plan date.
"""
import re

import pandas as pd

TOPIC = re.compile(r"gam(?:e|ing)|bgmi|free ?fire|minecraft|valorant|gta|pubg|ps5|xbox|"
                   r"review|unboxing|headphone|headset|earbud|laptop|smartphone", re.I)
BLOCKED = re.compile(r"18\+|\bnsfw\b|\badults? only\b|\bsex|\bporn|\bgore\b|\bgory\b|"
                     r"\bbrutal kill", re.I)


def brief_fit(posts, plan_date, last=40, min_topic=0.5, max_blocked=0.05):
    """One row per creator: topic share, blocked share and whether they fit."""
    past = posts[posts.published_at < plan_date].sort_values("published_at")
    past = past.groupby("channel_id").tail(last)
    title = past.title.fillna("")
    text = title + " " + past.tags.fillna("")
    table = pd.DataFrame({
        "channel_id": past.channel_id,
        "topic_share": text.str.contains(TOPIC),
        "blocked_share": text.str.contains(BLOCKED),
    }).groupby("channel_id").mean()
    table["fits"] = (table.topic_share >= min_topic) & (table.blocked_share <= max_blocked)
    return table


if __name__ == "__main__":
    data = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
    data["published_at"] = pd.to_datetime(data.published_at, utc=True)
    result = brief_fit(data, pd.Timestamp("2026-10-02", tz="UTC"))
    result.to_csv("reports/brief_fit.csv")
    print(f"{int(result.fits.sum())} of {len(result)} creators fit the brief")
    print(f"{int((result.blocked_share > 0.05).sum())} rejected for blocked content, "
          f"{int((result.topic_share < 0.5).sum())} for topic")
