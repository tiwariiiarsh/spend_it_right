"""Scores used by every Influencer Intel experiment."""
import numpy as np
import pandas as pd


def mae(y, pred):
    return float(np.mean(np.abs(np.asarray(y) - pred)))


def coverage(y, low, high):
    y = np.asarray(y)
    return float(np.mean((y >= low) & (y <= high)))


def bootstrap_gain(y, base_pred, model_pred, creators, n=1000, seed=42):
    """95% interval for (baseline error - model error), resampling creators.
    Both ends above zero means a clear win."""
    y = np.asarray(y)
    diff = np.abs(y - base_pred) - np.abs(y - model_pred)
    g = pd.DataFrame({"c": np.asarray(creators), "d": diff}).groupby("c").d.agg(["sum", "size"])
    total, size = g["sum"].to_numpy(), g["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    gains = total[idx].sum(1) / size[idx].sum(1)
    return float(diff.mean()), float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))
