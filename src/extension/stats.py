"""Statistics added by the extension (extension_methodology.md §8). The original paired bootstrap, p-value and Holm
functions in src/bootstrap.py are reused unchanged; this file only adds

  stratified_counts   class-stratified resampling, in the same (B, N) counts format as bootstrap.bootstrap_counts,
                      so bootstrap.bootstrap_accuracy works on it without any change
  family_table        one pre-declared family of paired differences -> estimate, 95% CI, p, Holm-adjusted p
  seed_summary        variation across training seeds (a different source of uncertainty from the bootstrap)
"""
import numpy as np
import pandas as pd

from src.bootstrap import bootstrap_p_value, holm, percentile_ci


def stratified_counts(labels, n_samples, seed):
    """(n_samples, N) counts. In every sample each class keeps its size: its images are redrawn WITH replacement from
    that class only. Same pairing as the original bootstrap: one set of counts is used for every model and condition."""
    labels = np.asarray(labels)
    order = np.argsort(labels, kind="stable")             # image positions grouped by class
    classes, start, size = np.unique(labels[order], return_index=True, return_counts=True)
    first = np.repeat(start, size)                          # for each sorted slot: where its class starts ...
    width = np.repeat(size, size)                           # ... and how many images the class has
    rng = np.random.default_rng(seed)
    counts = np.empty((n_samples, len(labels)), dtype=np.float32)
    for b in range(n_samples):
        drawn = order[first + (rng.random(len(labels)) * width).astype(int)]  # a random image of the same class
        counts[b] = np.bincount(drawn, minlength=len(labels))
    return counts


def family_table(point, samples, alpha=0.05):
    """point: {name: estimate}; samples: {name: (B,) bootstrap samples of the same difference}.
    All entries form ONE family: Holm is applied across exactly these tests and no others."""
    rows = []
    for name, est in point.items():
        lo, hi = percentile_ci(samples[name])
        rows.append({"contrast": name, "estimate": float(est), "ci_lo": float(lo), "ci_hi": float(hi),
                     "p": float(bootstrap_p_value(samples[name]))})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"])
    table["significant"] = table["p_holm"] < alpha
    return table


def seed_summary(per_seed):
    """per_seed: {seed: value} for one group and one quantity -> mean, SD (ddof=1), min, max, n.
    This is variation across TRAINING RUNS, not across images; it is reported next to, never inside, the bootstrap CI."""
    v = np.array(list(per_seed.values()), dtype=float)
    return {"n_seeds": len(v), "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
            "min": v.min(), "max": v.max()}


def format_p(p, n_samples):
    """Rule A6: p = 0 is reported as p < 2/B (the smallest non-zero two-sided bootstrap p-value)."""
    return f"< {2 / n_samples:.3g}" if p == 0 else f"{p:.3g}"
