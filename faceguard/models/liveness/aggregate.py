"""Fuse the per-frame scores of one door-entry attempt into one ``s_L`` in [0, 1]."""

import numpy as np

METHODS = ("mean_logit", "median_logit", "mean_prob", "median_prob")
_EPS = 1e-6


def sigmoid(x):
    """Numerically stable logistic function."""
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def prob_to_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def aggregate(logits, method: str = "mean_logit") -> float:
    """Fuse per-frame LIVE logits into a probability in [0, 1] (1 = real person).

    mean_logit / median_logit: combine logits, then sigmoid.
    mean_prob / median_prob:   sigmoid first, then combine probabilities.
    Median variants shrug off a single blurred frame; ``mean_logit`` is the default.
    """
    if method not in METHODS:
        raise ValueError(f"unknown aggregation {method!r}, available: {list(METHODS)}")
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise ValueError("aggregate needs at least one score")
    if method == "mean_logit":
        return float(sigmoid(x.mean()))
    if method == "median_logit":
        return float(sigmoid(np.median(x)))
    p = sigmoid(x)
    return float(p.mean() if method == "mean_prob" else np.median(p))
