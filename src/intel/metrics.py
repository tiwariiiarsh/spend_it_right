
import numpy as np


def mae(y, pred):
    """Mean absolute error."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return float(np.mean(np.abs(y - pred)))


def coverage(y, low, high):
    """Fraction of actual values inside prediction intervals."""
    y = np.asarray(y, dtype=float)
    return float(np.mean((y >= low) & (y <= high)))


def bootstrap_gain(y, baseline, model, groups, n_boot=1000, seed=42):
    """Bootstrap improvement in MAE over a baseline."""

    y = np.asarray(y, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    model = np.asarray(model, dtype=float)
    groups = np.asarray(groups)

    gain = np.abs(y - baseline) - np.abs(y - model)
    unique_groups = np.unique(groups)

    if len(unique_groups) < 2:
        raise ValueError("At least two distinct groups are required.")

    rng = np.random.default_rng(seed)
    estimates = []

    for _ in range(n_boot):
        sampled = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True
        )

        indices = np.concatenate([
            np.flatnonzero(groups == group)
            for group in sampled
        ])

        estimates.append(np.mean(gain[indices]))

    lower, upper = np.quantile(estimates, [0.025, 0.975])

    return float(np.mean(gain)), float(lower), float(upper)
