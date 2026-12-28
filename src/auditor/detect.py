"""One score per planted problem, plus the largest-jump baseline."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

NAMES = ("spike", "gap", "shift")


def fit_vectorizer(titles):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                           max_features=20000, sublinear_tf=True).fit(titles)


def spike_score(h):
    """A two-week window where views rise while likes per view fall, compared
    with the 60 days around it."""
    day = h.published_at.to_numpy().astype("datetime64[s]").astype(float) / 86400
    views = h.views.to_numpy(float)
    value = np.log1p(views)
    rate = np.log((h.likes.to_numpy(float) + 1) / (views + 1))
    short = h.is_short.to_numpy()
    for kind in (0, 1):                       # compare like with like
        same = short == kind
        if same.any():
            value[same] -= np.median(value[same])
            rate[same] -= np.median(rate[same])
    best = 0.0
    for start in day:
        inside = (day >= start) & (day < start + 14)
        around = (day >= start - 60) & (day < start + 74) & ~inside
        if inside.sum() >= 2 and around.sum() >= 5:
            rise = np.quantile(value[inside], 0.25) - np.median(value[around])
            drop = np.median(rate[around]) - np.quantile(rate[inside], 0.75)
            best = max(best, min(rise, drop) * np.sqrt(min(inside.sum(), 8)))
    return best


def gap_score(h, window_start, window_end):
    """Longest silence (edges included) as a share of the observed window."""
    times = [window_start, *h.published_at, window_end]
    longest = max(b - a for a, b in zip(times, times[1:]))
    return longest / (window_end - window_start)


def shift_score(h, vectorizer):
    """How unlike the earlier titles the last five are, against this creator's
    own normal variation between blocks of five."""
    x = vectorizer.transform(h.title.fillna(""))
    total = np.asarray(x.sum(axis=0)).ravel()

    def distance(a):
        block = np.asarray(x[a:a + 5].sum(axis=0)).ravel()
        rest = total - block
        return 1 - block @ rest / (np.linalg.norm(block) * np.linalg.norm(rest) + 1e-12)

    last = distance(x.shape[0] - 5)
    normal = [distance(a) for a in range(0, x.shape[0] - 9, 5)]
    return (last - np.mean(normal)) / (np.std(normal) + 0.02)


def scores(h, vectorizer, window_start, window_end):
    return {"spike": spike_score(h), "gap": gap_score(h, window_start, window_end),
            "shift": shift_score(h, vectorizer)}


def suspicion(found, reference):
    """How rare each score is among real histories; keep the strongest signal."""
    rare = {n: np.searchsorted(reference[n], found[n]) / len(reference[n]) for n in NAMES}
    reason = max(rare, key=rare.get)
    return rare[reason] + 0.001 * sum(rare.values()), reason


def jump_baseline(h):
    """Appendix rule: two posts in a row, each over the usual result, take the lower."""
    ratio = ((h.views + 1) / (h.usual + 1)).to_numpy()
    pairs = np.minimum(ratio[1:], ratio[:-1])
    pairs = pairs[~np.isnan(pairs)]
    return pairs.max() if len(pairs) else 0.0
