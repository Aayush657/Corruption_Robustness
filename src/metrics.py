"""Accuracy-based metrics (D1 §9).

Everything starts from one boolean array, correct[model, condition, image], built from the saved
prediction files. Conditions follow common.list_conditions: index 0 is matched clean, then
6 corruptions x 5 severities.

Most functions take an accuracy array A whose LAST axis is the condition axis. Any leading
axes are allowed, so the same code works for point estimates (models, conditions) and for
bootstrap samples (B, models, conditions).
"""
import numpy as np
import pandas as pd

from src.common import prediction_file


def load_correctness(pred_dir, model_names, conditions, subset):
    """Read predictions/<corruption>_<severity>.csv -> bool array (models, conditions, images).
    Images are put in subset order, so index i means the same image for every model and condition."""
    position = {f: i for i, f in enumerate(subset["filename"])}
    correct = np.zeros((len(model_names), len(conditions), len(subset)), dtype=bool)
    for k, (corruption, severity) in enumerate(conditions):
        df = pd.read_csv(prediction_file(pred_dir, f"{corruption}_{severity}.csv"))
        for m, model in enumerate(model_names):
            rows = df[df["model"] == model]
            # every subset image exactly once per model and condition (testing.md checks 6-7)
            assert len(rows) == len(subset) and rows["filename"].is_unique, (model, corruption, severity)
            idx = rows["filename"].map(position)
            assert not idx.isna().any(), "prediction file contains an image outside the subset"
            correct[m, k, idx.to_numpy()] = rows["correct"].to_numpy(dtype=bool)
    return correct


def accuracy(correct):
    """Top-1 accuracy A_k(f) = mean over images of 1[f(x_i) = y_i] (D1 eq. 1)."""
    return correct.mean(axis=-1)


def split_clean_corrupted(A, n_corruptions, n_severities):
    """A[..., 0] -> A0 (matched clean); A[..., 1:] -> A_cs with shape (..., corruptions, severities)."""
    return A[..., 0], A[..., 1:].reshape(*A.shape[:-1], n_corruptions, n_severities)


def absolute_drop(A0, Acs):
    return A0[..., None, None] - Acs  # D_cs = A0 - A_cs (D1 eq. 2)


def relative_drop(A0, Acs):
    return absolute_drop(A0, Acs) / A0[..., None, None]  # R_cs = D_cs / A0 (D1 eq. 3)


def per_corruption_accuracy(Acs):
    return Acs.mean(axis=-1)  # Abar_c = mean over the 5 severities (D1 eq. 4)


def mean_corrupted_accuracy(Acs):
    return per_corruption_accuracy(Acs).mean(axis=-1)  # mCA = mean over corruptions (D1 eq. 5)


def corruption_error(Acs, alexnet_err):
    """CE_c = [mean_s E_cs] / E_c^AlexNet with E = 1 - A (ImageNet-C definition).
    alexnet_err holds the severity-averaged AlexNet error per corruption, same order as Acs.
    On our subset with 6 corruptions this is NOT comparable to published mCE values."""
    return (1 - Acs).mean(axis=-1) / np.asarray(alexnet_err)


def flip_rate(correct):
    """Fraction of ALL images that are correct on clean but wrong under each corrupted condition.
    correct: (..., conditions, images) -> (..., conditions - 1)."""
    clean = correct[..., :1, :]
    return (clean & ~correct[..., 1:, :]).mean(axis=-1)


def kendall_tau(x, y):
    """Kendall's tau-a between two score lists (descriptive only, D1 §9).
    tau = (concordant - discordant) / number of pairs; tied pairs count as neither."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    s = sum(np.sign(x[i] - x[j]) * np.sign(y[i] - y[j]) for i in range(n) for j in range(i + 1, n))
    return s / (n * (n - 1) / 2)
