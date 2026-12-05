"""Extension metrics and statistics on examples whose answer is known by hand."""
import numpy as np
import pytest

from src import bootstrap as bs
from src.extension import metrics as xm
from src.extension import stats as st

CORR = ["gaussian_noise", "defocus_blur", "motion_blur", "brightness", "contrast", "jpeg_compression"]
SPLIT = {"seen": ["gaussian_noise", "defocus_blur"], "heldout_type": ["motion_blur"],
         "heldout_family": ["brightness", "contrast", "jpeg_compression"]}


def test_ece_by_hand():
    # perfectly calibrated: 4 images at confidence 0.75, 3 of them right -> ECE 0
    assert xm.expected_calibration_error([0.75] * 4, [1, 1, 1, 0]) == pytest.approx(0.0)
    # always 0.9 confident but only half right -> ECE = |0.5 - 0.9| = 0.4
    assert xm.expected_calibration_error([0.9] * 10, [1, 0] * 5) == pytest.approx(0.4)
    # two bins: (conf 0.2, acc 0) and (conf 0.8, acc 1), each half the data -> 0.5*0.2 + 0.5*0.2 = 0.2
    assert xm.expected_calibration_error([0.2, 0.2, 0.8, 0.8], [0, 0, 1, 1]) == pytest.approx(0.2)
    assert xm.expected_calibration_error([0.0, 1.0], [0, 1]) == pytest.approx(0.0)  # edges go into the end bins


def test_nll_and_brier_by_hand():
    assert xm.negative_log_likelihood([1.0, np.exp(-2)]) == pytest.approx(1.0)
    # one image, p = (0.5, 0.5, 0, ...), true class 0: (0.5-1)^2 + 0.5^2 = 0.5 = 1 - 2*0.5 + 0.5
    assert xm.brier_score([0.5], [0.5]) == pytest.approx(0.5)
    assert xm.brier_score([1.0], [1.0]) == pytest.approx(0.0)
    assert xm.negative_log_likelihood([0.0]) == pytest.approx(-np.log(1e-12))  # clamped, not infinite


def test_severity_slope_and_categories():
    sev = np.arange(1, 6)
    Acs = np.stack([0.8 - 0.1 * sev, 0.9 - 0.05 * sev, np.full(5, 0.5), 0.5 + 0.02 * sev, 0.7 - 0.1 * sev,
                    np.full(5, 0.6)])[None]                     # (1 model, 6, 5)
    assert np.allclose(xm.severity_slope(Acs), [[-0.1, -0.05, 0, 0.02, -0.1, 0]])
    cats = xm.category_means(Acs, CORR, SPLIT)
    assert np.allclose(cats["seen"], [(0.5 + 0.75) / 2]) and np.allclose(cats["heldout_type"], [0.5])
    assert np.allclose(cats["heldout_family"], [(0.56 + 0.4 + 0.6) / 3]) and np.allclose(cats["mca6"], [Acs.mean()])
    slopes = xm.category_slopes(np.repeat(Acs, 7, axis=0)[None], CORR, SPLIT)  # extra leading (bootstrap) axes work
    assert slopes["seen"].shape == (1, 7) and np.allclose(slopes["seen"], -0.075)
    assert xm.retention(0.8, 0.6) == pytest.approx(0.75)


def test_agreement_fixed_broken():
    ref = np.array([True, True, False, False])
    new = np.array([True, False, True, False])
    assert xm.fixed_and_broken(ref, new) == (0.25, 0.25)
    assert xm.agreement([1, 2, 3, 4], [1, 2, 0, 0]) == 0.5


def test_stratified_counts_keep_class_sizes():
    labels = np.repeat([0, 1, 2], [10, 10, 4])               # unequal sizes work too
    counts = st.stratified_counts(labels, n_samples=300, seed=0)
    assert counts.shape == (300, 24)
    for c in range(3):
        assert np.all(counts[:, labels == c].sum(axis=1) == (labels == c).sum())  # every class keeps its size
    assert np.array_equal(counts, st.stratified_counts(labels, 300, seed=0))   # reproducible
    assert counts[:, :10].std(axis=0).mean() > 0                                 # but it does resample
    # works with the ORIGINAL bootstrap_accuracy and is unbiased for accuracy
    correct = np.zeros((1, 1, 24), dtype=bool)
    correct[0, 0, :12] = True
    acc = bs.bootstrap_accuracy(correct, counts)[:, 0, 0]
    assert abs(acc.mean() - 0.5) < 0.02


def test_stratified_interval_narrower_when_classes_differ():
    # accuracy depends strongly on the class -> class composition varies under the image bootstrap only
    labels = np.repeat(np.arange(100), 10)
    correct = (labels % 2 == 0)[None, None, :]                 # even classes always right, odd always wrong
    img = bs.bootstrap_accuracy(correct, bs.bootstrap_counts(1000, 500, 0))[:, 0, 0]
    strat = bs.bootstrap_accuracy(correct, st.stratified_counts(labels, 500, 0))[:, 0, 0]
    assert strat.std() == pytest.approx(0.0) and img.std() > 0.01  # within-class: no variation left


def test_family_table_applies_holm_within_the_family():
    rng = np.random.default_rng(0)
    samples = {"big": rng.normal(0.05, 0.01, 2000), "zero": rng.normal(0.0, 0.01, 2000),
               "small": rng.normal(0.02, 0.01, 2000)}
    point = {k: v.mean() for k, v in samples.items()}
    t = st.family_table(point, samples)
    assert list(t["contrast"]) == ["big", "zero", "small"]
    assert np.allclose(t["p_holm"], bs.holm(t["p"]))
    assert t.set_index("contrast").loc["big", "significant"] and not t.set_index("contrast").loc["zero", "significant"]
    lo, hi = t.set_index("contrast").loc["big", ["ci_lo", "ci_hi"]]
    assert lo < 0.05 < hi


def test_seed_summary_and_p_format():
    s = st.seed_summary({0: 1.0, 1: 2.0, 2: 3.0})
    assert s["n_seeds"] == 3 and s["mean"] == 2.0 and s["sd"] == pytest.approx(1.0) and s["min"] == 1.0
    assert np.isnan(st.seed_summary({0: 1.0})["sd"])          # one seed: no spread can be estimated
    assert st.format_p(0.0, 2000) == "< 0.001" and st.format_p(0.0123, 2000) == "0.0123"
