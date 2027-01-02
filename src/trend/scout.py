"""Step 5: Trend Scout.  Development: python src/trend/scout.py
After the Day 12 freeze only:          python src/trend/scout.py --final
"""
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

WEEK = pd.Timedelta(weeks=1)
TEST_START = pd.Timestamp("2026-10-02")
TOPICS_BEFORE = pd.Timestamp("2026-08-07")     # topics are fixed from training data
STOP = set("the a an and or of in on to for with is are this that my your new best how "
           "you i we it at from by vs video videos shorts short viral trending subscribe "
           "shortsfeed ytshorts youtubeshorts youtube feed hindi india".split())
FEATURES = ["w1", "w2", "w3", "w4", "last4", "prev4", "older8", "momentum", "accel",
            "creators", "share", "month"]


def terms(title):
    """Hashtags and words of a title, without generic ones."""
    words = re.findall(r"[a-z][a-z0-9]{2,}", str(title).lower())
    return {w for w in words if w not in STOP}


NAMED = """minecraft bgmi pubg freefire gta valorant roblox fortnite cod warzone fifa efootball
cricket granny horror chess amongus pokemon mario zelda spiderman batman ghost forza asphalt
beamng gtav fivem roleplay esports scrims rank squad clutch sniper zombie survival anime
playstation ps5 ps4 xbox nintendo steam emulator android ios mobile gaming gameplay livestream
iphone ipad macbook apple samsung galaxy oneplus xiaomi redmi poco realme vivo iqoo oppo
motorola nothing pixel google nokia tecno infinix lava laptop tablet smartwatch watch
earbuds headphone headset speaker soundbar camera drone gopro monitor keyboard mouse
processor snapdragon mediatek nvidia rtx amd intel graphics router wifi charger powerbank
unboxing review comparison setup budget flagship foldable windows chatgpt gemini robot""".split()


def topic_table(posts, size=300):
    """Keep the named topics that at least 5 creators used in training data."""
    train = posts[posts.published_at < TOPICS_BEFORE]
    long = train.assign(t=train.title.map(terms).map(list)).explode("t").dropna(subset=["t"])
    creators = long.groupby("t").channel_id.nunique()
    return [t for t in dict.fromkeys(NAMED) if creators.get(t, 0) >= 5]


def explode(posts, topics):
    keep = set(topics)
    long = posts.assign(topic=posts.title.map(lambda x: list(terms(x) & keep)))
    return long.explode("topic").dropna(subset=["topic"])[["topic", "published_at", "channel_id"]]


def rows_at(long, posts, topics, day, with_target):
    """Features from before `day`; target is growth in the four weeks after it."""
    def count(a, b):
        part = long[(long.published_at >= a) & (long.published_at < b)]
        return part.groupby("topic").size().reindex(topics, fill_value=0)

    x = pd.DataFrame(index=topics)
    for i in range(1, 5):
        x[f"w{i}"] = count(day - i * WEEK, day - (i - 1) * WEEK)
    x["last4"] = count(day - 4 * WEEK, day)
    x["prev4"] = count(day - 8 * WEEK, day - 4 * WEEK)
    x["older8"] = count(day - 16 * WEEK, day - 8 * WEEK) / 2
    x["momentum"] = np.log((x.last4 + 5) / (x.prev4 + 5))
    x["accel"] = np.log((x.w1 + x.w2 + 2) / (x.w3 + x.w4 + 2))
    recent = long[(long.published_at >= day - 4 * WEEK) & (long.published_at < day)]
    x["creators"] = recent.groupby("topic").channel_id.nunique().reindex(topics, fill_value=0)
    total = ((posts.published_at >= day - 4 * WEEK) & (posts.published_at < day)).sum()
    x["share"] = x.last4 / max(total, 1)
    x["month"] = day.month
    if with_target:
        x["growth"] = (count(day, day + 4 * WEEK) + 5) / (x.last4 + 5)
    x = x[x.last4 + x.prev4 >= 10]
    return x.assign(day=day).rename_axis("topic").reset_index()


def forecast(long, posts, topics, day, fit_on=None):
    """`long` and `posts` must hold creators used in training only for fitting."""
    """Train only on weeks whose four-week outcome had ended before `day`."""
    first = posts.published_at.min() + 16 * WEEK
    origins = pd.date_range(end=day - 4 * WEEK, start=first, freq="7D")
    a, b = fit_on or (long, posts)
    train = pd.concat([rows_at(a, b, topics, d, True) for d in origins])
    model = lgb.train(dict(objective="huber", learning_rate=0.02, num_leaves=15,
                           min_data_in_leaf=100, lambda_l2=5.0, seed=42,
                           deterministic=True, force_row_wise=True, verbose=-1),
                      lgb.Dataset(train[FEATURES], np.log(train.growth)), 300)
    now = rows_at(long, posts, topics, day, False)
    now["predicted_growth"] = np.exp(model.predict(now[FEATURES]))
    return now.sort_values("predicted_growth", ascending=False)


def hits(score, growth):
    """Of the top 10 by score, how many are among the fastest-growing 20%."""
    fast = set(growth.sort_values(ascending=False).head(int(np.ceil(len(growth) * 0.2))).index)
    return len(fast & set(score.sort_values(ascending=False).head(10).index))


def main():
    final = "--final" in sys.argv
    posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
    if final:
        test = pd.read_csv("data/processed/posts_test_LOCKED.csv.gz", low_memory=False)
        posts = pd.concat([posts, test], ignore_index=True)
    else:
        posts = posts[(posts.is_unseen == 0) & posts.split.isin(["train", "tune"])]
    posts["published_at"] = pd.to_datetime(posts.published_at, utc=True).dt.tz_localize(None)

    seen = posts[posts.is_unseen == 0]
    topics = topic_table(seen)
    long = explode(posts, topics)
    seen_long = explode(seen, topics)
    # development: the last 12 weekly dates whose outcome ends before the test
    days = (pd.date_range(TEST_START, periods=5, freq="7D") if final
            else pd.date_range(end=TEST_START - 4 * WEEK, periods=12, freq="7D"))

    rows = []
    for day in days:
        pred = forecast(long, posts, topics, day, (seen_long, seen)).set_index("topic")
        truth = rows_at(long, posts, topics, day, True).set_index("topic").growth
        pred = pred.loc[truth.index]
        rows.append({"day": day.date(), "model": hits(pred.predicted_growth, truth),
                     "last_month": hits(pred.momentum, truth),
                     "reversal": hits(-pred.momentum, truth), "topics": len(truth)})

    table = pd.DataFrame(rows)
    result = (f"# Trend Scout ({'final' if final else 'development'}, {len(days)} dates, "
              f"{len(topics)} fixed topics)\n\n| Method | Average hits in top 10 |\n| --- | --- |\n"
              f"| LightGBM | {table.model.mean():.2f} |\n"
              f"| Last month's fastest growers | {table.last_month.mean():.2f} |\n"
              f"| Our extra: last month's biggest fallers | {table.reversal.mean():.2f} |\n"
              f"| Random choice | 2.00 |\n")
    name = "final" if final else "dev"
    Path(f"reports/trend_{name}.md").write_text(result, encoding="utf-8")
    table.to_csv(f"reports/trend_{name}_by_date.csv", index=False)
    top = forecast(long, posts, topics, days[0] if final else TEST_START, (seen_long, seen))
    top[["topic", "last4", "predicted_growth"]].head(20).to_csv("reports/trend_top.csv", index=False)
    print(result)
    print(table.to_string(index=False))
    print("\nTop 10 now:", ", ".join(top.topic.head(10)))


if __name__ == "__main__":
    main()
