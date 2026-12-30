"""NumPy-only seed-level statistics and percentile bootstrap confidence intervals."""
import numpy as np


def interquartile_mean(values):
    data = np.sort(np.asarray(values, dtype=float).ravel())
    if not len(data):
        raise ValueError("At least one value is required")
    left, right = len(data) * 0.25, len(data) * 0.75
    weights = np.maximum(0, np.minimum(np.arange(1, len(data) + 1), right) - np.maximum(np.arange(len(data)), left))
    return float(np.sum(data * weights) / np.sum(weights))


def summarize(values, bootstrap_samples=2000, seed=0):
    data = np.asarray(values, dtype=float).ravel()
    if len(data) == 0 or not np.all(np.isfinite(data)) or bootstrap_samples < 1:
        raise ValueError("Expected finite nonempty values and positive bootstrap_samples")
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(data, size=(bootstrap_samples, len(data)), replace=True), axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"n": len(data), "mean": float(np.mean(data)), "std": float(np.std(data, ddof=1)) if len(data) > 1 else None,
            "ci_low": float(low), "ci_high": float(high), "iqm": interquartile_mean(data)}
