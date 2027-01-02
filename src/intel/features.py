"""Features for Influencer Intel. Everything comes from before the post date."""
import numpy as np
import pandas as pd

# Known on a plan date (model B)
HISTORY = ["n_hist", "anchor_log", "std", "last", "last3", "long_run", "short_share",
           "short_vs_all", "long_vs_all", "like_rate", "comment_rate",
           "days_since_post", "days_per_post"]
# Known only once the post exists (model A adds these)
POST = ["is_short", "duration_log", "hour", "weekday", "title_len", "hashtags",
        "same_format", "n_same", "title_similarity"]


def words(title):
    return set(str(title).lower().split())


def build(posts, max_history=None, min_age_days=7):
    """One row per scorable post.

    max_history=3 shows the model only the latest 3 allowed posts.
    target = log((views+1)/(anchor+1)), where anchor is the median the model can
    see (equal to the usual result when max_history is None).
    """
    gap = np.timedelta64(min_age_days, "D")
    day = np.timedelta64(1, "D")
    rows = []
    for _, g in posts.groupby("channel_id"):
        g = g.sort_values(["published_at", "video_id"])
        t = g["published_at"].to_numpy()
        views = g["views"].to_numpy()
        logv = np.log1p(views)
        short = g["is_short"].to_numpy()
        like = g["likes"].to_numpy() / (views + 1)
        comment = g["comments"].to_numpy() / (views + 1)
        titles = [words(x) for x in g["title"].fillna("")]
        allowed = np.searchsorted(t, t - gap, side="right")

        for i, r in enumerate(g.itertuples()):
            if not r.scorable:
                continue
            k = allowed[i]
            start = 0 if max_history is None else max(0, k - max_history)
            seen = slice(start, k)
            last10 = slice(max(start, k - 10), k)
            anchor = np.log1p(np.median(views[last10]))
            v, s = logv[seen], short[seen]
            same = v[s == short[i]][-10:]
            shorts, longs = v[s == 1][-10:], v[s == 0][-10:]
            past = set().union(*titles[last10])
            before = np.searchsorted(t, t[i], side="left")   # publish dates are public
            recent_dates = t[max(start, before - 10):before]
            rows.append({
                "video_id": r.video_id, "channel_id": r.channel_id, "split": r.split,
                "is_unseen": r.is_unseen, "published_at": r.published_at,
                "title": f"{r.title} {r.tags if isinstance(getattr(r, 'tags', None), str) else ''}", "y": r.y, "usual_log": np.log1p(r.usual),
                "target": logv[i] - anchor,
                "n_hist": len(v), "anchor_log": anchor,
                "std": logv[last10].std(),
                "last": v[-1] - anchor,
                "last3": np.median(v[-3:]) - anchor,
                "long_run": np.median(v[-30:]) - anchor,
                "short_share": s[-30:].mean(),
                "short_vs_all": np.median(shorts) - anchor if len(shorts) else np.nan,
                "long_vs_all": np.median(longs) - anchor if len(longs) else np.nan,
                "like_rate": np.median(like[last10]),
                "comment_rate": np.median(comment[last10]),
                "days_since_post": (t[i] - recent_dates[-1]) / day,
                "days_per_post": (t[i] - recent_dates[0]) / day / len(recent_dates),
                "is_short": short[i], "duration_log": np.log1p(r.seconds),
                "hour": r.published_at.hour, "weekday": r.published_at.dayofweek,
                "title_len": len(str(r.title)), "hashtags": str(r.title).count("#"),
                "same_format": np.median(same) - anchor if len(same) else np.nan,
                "n_same": len(same),
                "title_similarity": len(titles[i] & past) / max(len(titles[i]), 1),
            })
    return pd.DataFrame(rows)


def plan_frame(past, day):
    """One row per creator, using only what is known on the plan date."""
    dummy = past.groupby("channel_id").tail(1).copy()
    old = past[past.published_at <= day - pd.Timedelta(days=7)]
    usual = old.groupby("channel_id").views.apply(lambda v: v.tail(10).median())
    dummy["usual"] = dummy.channel_id.map(usual)
    dummy["published_at"], dummy["video_id"], dummy["y"], dummy["scorable"] = day, "~next", 0.0, 1
    both = pd.concat([past.assign(scorable=0), dummy.dropna(subset=["usual"])], ignore_index=True)
    return build(both).set_index("channel_id")


def plan_samples(posts, days):
    """Plan-date history paired with each post published in the next 28 days."""
    out = []
    for day in days:
        x = plan_frame(posts[posts.published_at < day], day)
        nxt = posts[(posts.published_at >= day) & (posts.published_at < day + pd.Timedelta(days=28))]
        cols = list(dict.fromkeys(HISTORY + ["anchor_log", "usual_log"]))
        m = nxt[["channel_id", "views"]].join(x[cols],
                                              on="channel_id", how="inner")
        m["target"] = np.log1p(m.views) - m.anchor_log
        m["y"] = np.log1p(m.views) - m.usual_log
        out.append(m)
    return pd.concat(out, ignore_index=True)
