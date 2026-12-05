"""Metrics added by the extension (extension_methodology.md §7). The original metrics in src/metrics.py are reused,
not copied. As in the original, functions that take accuracies accept any leading axes (e.g. bootstrap samples)."""
import numpy as np

SEVERITIES = np.arange(1, 6)


def category_means(Acs, corruptions, split):
    """Acs: (..., corruptions, severities) accuracy. Returns the four quantities the hypotheses are about,
    each with shape (...): seen, heldout_type, heldout_family (means over corruptions and severities), mca6."""
    def mean_of(names):
        return Acs[..., [corruptions.index(c) for c in names], :].mean(axis=(-2, -1))
    return {"seen": mean_of(split["seen"]), "heldout_type": mean_of(split["heldout_type"]),
            "heldout_family": mean_of(split["heldout_family"]), "mca6": Acs.mean(axis=(-2, -1))}


def severity_slope(Acs):
    """Least-squares slope of accuracy against severity 1..5 for every corruption: (..., C, S) -> (..., C).
    Negative = accuracy falls as the corruption gets stronger; closer to 0 = less sensitive to severity."""
    s = SEVERITIES - SEVERITIES.mean()
    return (Acs * s).sum(axis=-1) / (s * s).sum()


def category_slopes(Acs, corruptions, split):
    """Mean severity slope over the corruptions of each category (RQ5)."""
    slope = severity_slope(Acs)
    return {k: slope[..., [corruptions.index(c) for c in split[k]]].mean(axis=-1)
            for k in ("seen", "heldout_type", "heldout_family")}


def retention(A0, mca):
    """Robustness retention = mCA / clean accuracy: the share of clean accuracy kept under corruption."""
    return mca / A0


def expected_calibration_error(confidence, correct, n_bins=15):
    """ECE with equal-width confidence bins (Guo et al., 2017): sum over bins of (bin share) x |accuracy - confidence|.
    A confidence of exactly 0 goes into the first bin, 1.0 into the last."""
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    bins = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return ece


def negative_log_likelihood(p_true):
    return float(-np.log(np.clip(p_true, 1e-12, 1)).mean())


def brier_score(p_true, sum_p_sq):
    """Multi-class Brier score: sum_k (p_k - 1[k = y])^2 = 1 - 2 p_y + sum_k p_k^2, averaged over images."""
    return float((1 - 2 * np.asarray(p_true) + np.asarray(sum_p_sq)).mean())


def agreement(pred_a, pred_b):
    """Fraction of images with the same predicted class."""
    return float((np.asarray(pred_a) == np.asarray(pred_b)).mean())


def fixed_and_broken(correct_ref, correct_new):
    """Images wrong for the reference but right for the new model (fixed), and the reverse (broken), as fractions."""
    return float((~correct_ref & correct_new).mean()), float((correct_ref & ~correct_new).mean())
