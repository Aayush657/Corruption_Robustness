"""Paired bootstrap over images and Holm correction (D1 §11).

One bootstrap sample = n image indices drawn with replacement. We store it as a vector of
counts (how often each image was drawn). The bootstrapped accuracy of any model under any
condition is then a weighted mean of its correctness flags with those counts as weights.
The SAME counts are used for all models and all conditions, which keeps the pairing:
an image that is hard for one model stays in (or out of) the sample for every model.
"""
import numpy as np


def bootstrap_counts(n_images, n_samples, seed):
    """(n_samples, n_images) array; row b = how many times each image appears in sample b."""
    rng = np.random.default_rng(seed)
    counts = np.empty((n_samples, n_images), dtype=np.float32)
    for b in range(n_samples):
        drawn = rng.integers(0, n_images, size=n_images)       # resample image indices
        counts[b] = np.bincount(drawn, minlength=n_images)
    return counts


def bootstrap_accuracy(correct, counts):
    """correct: (models, conditions, images) bool; counts: (B, images).
    Returns (B, models, conditions): accuracy of every model/condition in every sample."""
    M, K, N = correct.shape
    flat = correct.reshape(M * K, N).astype(np.float32)
    acc = flat @ counts.T / N                                   # weighted mean per sample
    return acc.T.reshape(len(counts), M, K)


def percentile_ci(samples, level=0.95):
    """Percentile interval over the bootstrap axis (axis 0): 2.5th to 97.5th percentile."""
    tail = (1 - level) / 2 * 100
    return np.percentile(samples, [tail, 100 - tail], axis=0)


def bootstrap_p_value(samples):
    """Two-sided bootstrap p-value of a difference (D1 §11):
    2 x min(fraction of samples <= 0, fraction >= 0), capped at 1."""
    below = (samples <= 0).mean(axis=0)
    above = (samples >= 0).mean(axis=0)
    return np.minimum(1.0, 2 * np.minimum(below, above))


def holm(p_values):
    """Holm (1979) step-down adjusted p-values. Sort p ascending; the i-th smallest
    (i = 0, 1, ...) is multiplied by (m - i); adjusted values are made non-decreasing
    and capped at 1. A test is rejected when its adjusted p-value is below alpha."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for i, j in enumerate(np.argsort(p, kind="stable")):
        running_max = max(running_max, (m - i) * p[j])
        adjusted[j] = min(1.0, running_max)
    return adjusted
