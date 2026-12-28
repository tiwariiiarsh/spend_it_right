"""Plant the three test problems from the appendix into real histories."""
import re

import numpy as np
import pandas as pd

GAMING = re.compile(r"gam(?:e|ing)|bgmi|free ?fire|minecraft|valorant|gta|pubg|ps5|xbox", re.I)


def topics(posts):
    """'gaming', 'tech' or 'mixed' for each creator, from title keywords."""
    share = posts.title.fillna("").str.contains(GAMING).groupby(posts.channel_id).mean()
    return share.map(lambda s: "gaming" if s >= 0.6 else "tech" if s <= 0.15 else "mixed")


def spike(history, rng):
    """Multiply views by 5 in a random two-week period with at least two posts."""
    h = history.copy()
    t = h.published_at
    starts = [s for s in t if ((t >= s) & (t < s + pd.Timedelta(days=14))).sum() >= 2]
    s = starts[rng.integers(len(starts))]
    h.loc[(t >= s) & (t < s + pd.Timedelta(days=14)), "views"] *= 5
    return h


def delete_third(history, rng):
    """Delete every post in one continuous stretch covering a third of the history."""
    t = history.published_at
    length = (t.max() - t.min()) / 3
    start = t.min() + length * 2 * rng.random()
    return history[~((t >= start) & (t <= start + length))].copy()


def swap_last_five(history, donor, rng):
    """Replace the last five posts with a donor's posts (the dates are kept)."""
    h = history.copy()
    first = rng.integers(0, len(donor) - 4)
    cols = ["title", "views", "likes", "comments", "seconds", "is_short"]
    h.loc[h.index[-5:], cols] = donor.iloc[first:first + 5][cols].to_numpy()
    return h


def make_draw(histories, topic, seed):
    """50 random creators, 10 altered. Returns (histories, {creator: problem})."""
    rng = np.random.default_rng(seed)
    ids = sorted(c for c, h in histories.items() if len(h) >= 20)
    chosen = rng.choice(ids, 50, replace=False).tolist()
    clear = [c for c in chosen if topic[c] != "mixed"]
    swapped = rng.choice(clear, 4, replace=False).tolist()
    others = rng.choice([c for c in chosen if c not in swapped], 6, replace=False).tolist()
    labels = {**{c: "swap" for c in swapped}, **{c: "spike" for c in others[:3]},
              **{c: "gap" for c in others[3:]}}

    draw = {c: histories[c] for c in chosen}
    for c, kind in labels.items():
        if kind == "spike":
            draw[c] = spike(draw[c], rng)
        elif kind == "gap":
            draw[c] = delete_third(draw[c], rng)
        else:
            unrelated = [d for d in ids if d not in chosen
                         and topic[d] not in (topic[c], "mixed")]
            donor = histories[unrelated[rng.integers(len(unrelated))]]
            draw[c] = swap_last_five(draw[c], donor, rng)
    return draw, labels
