"""Checks 8-11 of documentation/testing.md: metrics, bootstrap and Holm on examples whose
answer is known by hand. Run from the repository root:  python -m pytest -q"""
import numpy as np

from src import bootstrap as bs
from src import metrics as mt


def test_accuracy_and_drops_hand_example():
    # 1 model, 3 conditions (clean, c1_s1, c1_s2), 4 images
    correct = np.array([[[1, 1, 1, 0],    # clean: 3/4
                         [1, 0, 1, 0],    # severity 1: 2/4
                         [0, 0, 1, 0]]],  # severity 2: 1/4
                       dtype=bool)
    A = mt.accuracy(correct)
    assert np.allclose(A, [[0.75, 0.5, 0.25]])
    A0, Acs = mt.split_clean_corrupted(A, n_corruptions=1, n_severities=2)
    assert np.allclose(mt.absolute_drop(A0, Acs), [[[0.25, 0.5]]])
    assert np.allclose(mt.relative_drop(A0, Acs), [[[1 / 3, 2 / 3]]])
    assert np.allclose(mt.per_corruption_accuracy(Acs), [[0.375]])
    assert np.allclose(mt.mean_corrupted_accuracy(Acs), [0.375])
    # CE: mean error (0.5 + 0.75) / 2 = 0.625, divided by an AlexNet error of 0.8
    assert np.allclose(mt.corruption_error(Acs, [0.8]), [[0.78125]])
    # flips: images correct on clean (0, 1, 2) but wrong after corruption
    # severity 1 -> image 1 only (1/4); severity 2 -> images 0 and 1 (2/4)
    assert np.allclose(mt.flip_rate(correct), [[0.25, 0.5]])


def test_kendall_tau():
    assert mt.kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert mt.kendall_tau([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    assert np.isclose(mt.kendall_tau([1, 2, 3, 4], [20, 10, 30, 40]), 4 / 6)  # one swapped pair: (5-1)/6


def test_shuffled_labels_give_chance_accuracy():
    # Check 11: random predictions over 1,000 classes are right about 0.1% of the time.
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 1000, 200_000)
    preds = rng.permutation(labels)
    acc = (preds == labels).mean()
    assert 0.0005 < acc < 0.0015


def test_bootstrap_counts_are_resamples():
    counts = bs.bootstrap_counts(n_images=50, n_samples=7, seed=3)
    assert counts.shape == (7, 50) and np.all(counts.sum(axis=1) == 50)
    # the same seed gives the same samples (reproducibility)
    assert np.array_equal(counts, bs.bootstrap_counts(50, 7, seed=3))


def test_weighted_accuracy_equals_explicit_resample():
    rng = np.random.default_rng(1)
    correct = rng.random((2, 3, 40)) < 0.6
    counts = bs.bootstrap_counts(40, 5, seed=4)
    boot = bs.bootstrap_accuracy(correct, counts)
    for b in range(5):
        idx = np.repeat(np.arange(40), counts[b].astype(int))  # rebuild the drawn indices
        assert np.allclose(boot[b], correct[:, :, idx].mean(axis=-1))


def test_bootstrap_standard_error_matches_theory():
    # One model, 10,000 images, accuracy 0.75 -> SE = sqrt(0.75 * 0.25 / 10000) = 0.00433 (D1 §11)
    n = 10_000
    correct = np.zeros((1, 1, n), dtype=bool)
    correct[0, 0, : int(0.75 * n)] = True
    boot = bs.bootstrap_accuracy(correct, bs.bootstrap_counts(n, 2000, seed=0))[:, 0, 0]
    assert abs(boot.std() - 0.00433) < 0.0005
    lo, hi = bs.percentile_ci(boot)
    assert lo < 0.75 < hi and 0.015 < hi - lo < 0.019  # about +/- 1.96 SE


def test_paired_difference():
    n = 10_000
    rng = np.random.default_rng(2)
    b = rng.random(n) < 0.7
    a = b.copy()
    a[np.flatnonzero(~b)[:100]] = True          # A = B plus 100 extra correct images
    correct = np.stack([a, b])[:, None, :]      # (2 models, 1 condition, n)
    boot = bs.bootstrap_accuracy(correct, bs.bootstrap_counts(n, 2000, seed=0))
    diff = boot[:, 0, 0] - boot[:, 1, 0]
    assert np.all(diff > 0)                     # pairing: A never loses to B in any sample
    assert bs.bootstrap_p_value(diff) == 0.0
    # identical models: every difference is exactly 0 -> p = 1
    same = bs.bootstrap_accuracy(np.stack([b, b])[:, None, :], bs.bootstrap_counts(n, 200, 0))
    assert bs.bootstrap_p_value(same[:, 0, 0] - same[:, 1, 0]) == 1.0


def test_bootstrap_p_value_by_hand():
    # 10 samples: 2 are <= 0, 8 are >= 0 -> p = 2 * min(0.2, 0.8) = 0.4
    x = np.array([-0.2, -0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    assert np.isclose(bs.bootstrap_p_value(x), 0.4)
    assert bs.bootstrap_p_value(np.full(10, -1.0)) == 0.0


def test_holm_hand_example():
    # p = [0.01, 0.04, 0.03, 0.005], m = 4. Sorted: 0.005*4 = 0.02; 0.01*3 = 0.03;
    # 0.03*2 = 0.06; 0.04*1 = 0.04 -> raised to 0.06 (adjusted values never decrease).
    adjusted = bs.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    assert list(adjusted < 0.05) == [True, False, False, True]
    # 0.5*2 = 1.0; 0.9*1 = 0.9 is raised to 1.0 because adjusted values never decrease
    assert np.allclose(bs.holm([0.5, 0.9]), [1.0, 1.0])
