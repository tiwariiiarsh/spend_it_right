"""Step 3: train and check Influencer Intel on training and tuning data only.

Run: python src/intel/train.py
"""
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import HISTORY, POST, build, plan_samples          # noqa: E402
from metrics import bootstrap_gain, coverage, mae  # noqa: E402

SEED = 42
QUANTILES = (0.1, 0.5, 0.9)
TEXT = [f"text_{i}" for i in range(32)]


def fit_text(train_titles):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=30000)
    svd = TruncatedSVD(n_components=len(TEXT), random_state=SEED)
    svd.fit(vec.fit_transform(train_titles))
    return vec, svd


def add_text(frame, vec, svd):
    z = svd.transform(vec.transform(frame["title"]))
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(z, columns=TEXT)], axis=1)


def fit(train, stop, cols):
    models = {}
    for q in QUANTILES:
        params = dict(objective="quantile", alpha=q, metric="quantile", learning_rate=0.02,
                      num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                      lambda_l2=5.0, seed=SEED, deterministic=True, force_row_wise=True,
                      verbose=-1)
        models[q] = lgb.train(params, lgb.Dataset(train[cols], train.target), 3000,
                              valid_sets=[lgb.Dataset(stop[cols], stop.target)],
                              callbacks=[lgb.early_stopping(100, verbose=False)])
    return models


def predict(models, frame, cols):
    """Quantiles of y = log((views+1)/(usual+1))."""
    p = np.column_stack([models[q].predict(frame[cols]) for q in QUANTILES])
    p.sort(axis=1)                      # quantiles must not cross
    return p + (frame.anchor_log - frame.usual_log).to_numpy()[:, None]


def margin(p, y):
    """Conformal calibration: how much to widen the range for 80% coverage."""
    score = np.maximum(p[:, 0] - y, y - p[:, 2])
    level = min(1.0, np.ceil((len(score) + 1) * 0.8) / len(score))
    return float(np.quantile(score, level))


def crossfit_range(p, frame):
    """Calibrate on half the creators, measure on the other half, then swap."""
    ids = np.random.default_rng(SEED).permutation(frame.channel_id.unique())
    first = frame.channel_id.isin(ids[: len(ids) // 2]).to_numpy()
    y = frame.y.to_numpy()
    low, high = np.empty(len(y)), np.empty(len(y))
    for part in (first, ~first):
        m = margin(p[~part], y[~part])
        low[part], high[part] = p[part, 0] - m, p[part, 2] + m
    return coverage(y, low, high), float(np.mean(high - low))


def main():
    posts = pd.read_csv("data/processed/posts_dev.csv.gz", low_memory=False)
    posts["published_at"] = pd.to_datetime(posts["published_at"], utc=True).dt.tz_localize(None)

    full, three = build(posts), build(posts, max_history=3)
    full, three = full[full.is_unseen == 0], three[three.is_unseen == 0]

    # first half of tuning: early stopping.  second half: calibration and scores.
    half = pd.Timestamp("2026-09-04")
    train = full[full.split == "train"]
    train3 = three[three.split == "train"].sample(frac=0.3, random_state=SEED)
    stop = full[(full.split == "tune") & (full.published_at < half)]
    check = full[(full.split == "tune") & (full.published_at >= half)]
    check3 = three[(three.split == "tune") & (three.published_at >= half)]

    vec, svd = fit_text(train.title)
    train, train3, stop, check, check3 = (
        add_text(f, vec, svd) for f in (train, train3, stop, check, check3))
    train_all = pd.concat([train, train3], ignore_index=True)

    lines = [f"# Influencer Intel on tuning data (4 Sep to 1 Oct, {len(check)} posts)", "",
             "| Method | Error | 80% range coverage | Range width |", "| --- | --- | --- | --- |",
             f"| Usual result | {mae(check.y, 0):.4f} | | |"]
    lo, hi = np.quantile(train.y, [0.1, 0.9])
    lines[-1] = f"| Usual result | {mae(check.y, 0):.4f} | {coverage(check.y, lo, hi):.1%} | {hi - lo:.3f} |"
    fmt = check.same_format.fillna(0).to_numpy()
    lines.append(f"| Same-format median | {mae(check.y, fmt):.4f} | | |")

    saved = {"vectorizer": vec, "svd": svd}
    notes = []
    for name, cols, test_frames in [
        ("A: post model", HISTORY + POST + TEXT, [("", check), (", 3 posts only", check3)]),

    ]:
        models = fit(train_all, stop, cols)
        for suffix, frame in test_frames:
            p = predict(models, frame, cols)
            cov, width = crossfit_range(p, frame)
            lines.append(f"| {name}{suffix} | {mae(frame.y, p[:, 1]):.4f} | {cov:.1%} | {width:.3f} |")
            if not suffix:
                for label, base in [("usual result", 0.0), ("same-format median", fmt)]:
                    g, a, b = bootstrap_gain(frame.y, base, p[:, 1], frame.channel_id)
                    notes.append(f"- {name} gain over {label}: {g:.4f} (95% interval {a:.4f} to {b:.4f})")
                key = name[0]
                saved[key] = {"models": models, "cols": cols, "margin": margin(p, frame.y.to_numpy())}
                if key == "A":
                    imp = pd.Series(models[0.5].feature_importance("gain"), index=cols)
                    top = ", ".join(imp.sort_values(ascending=False).head(8).index)

    seen_posts = posts[posts.is_unseen == 0]
    tune0 = posts[posts.split == "tune"].published_at.min().normalize()
    w = lambda n: tune0 - pd.Timedelta(weeks=n)
    first = min(posts.published_at.min().normalize() + pd.Timedelta(days=90), w(32))
    first = max(first, w(104))   # at most two years of plan dates
    weekly = lambda a, b: plan_samples(seen_posts, pd.date_range(a, b, freq="7D"))
    fit_b, stop_b, cal_b = weekly(first, w(20)), weekly(w(16), w(12)), weekly(w(8), w(4))
    models = fit(fit_b, stop_b, HISTORY)
    p = predict(models, cal_b, HISTORY)
    saved["B"] = {"models": models, "cols": HISTORY, "margin": margin(p, cal_b.y.to_numpy())}
    notes.append(f"- B retrained on plan dates: error {mae(cal_b.y, p[:, 1]):.4f} vs usual "
                 f"{mae(cal_b.y, 0):.4f} on {len(cal_b)} calibration rows before tuning")
    result = "\n".join(lines + [""] + notes + ["", f"Most useful features in model A: {top}", ""])
    Path("models").mkdir(exist_ok=True)
    joblib.dump(saved, "models/intel.joblib")
    Path("reports/intel_results.md").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
