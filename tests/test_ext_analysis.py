"""Extension analysis on synthetic predictions with planted answers, Grad-CAM basics, and the CPU end-to-end test."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.analysis import run_analysis
from src.common import condition_name, list_conditions, load_config
from src.extension import synthetic_pilot as sp
from src.extension.analysis import baseline_analysis, training_analysis
from src.extension.config import load_ext_config
from src.extension.gradcam import grad_cam
from src.extension.train import build_model
from test_analysis import fake_study  # the original planted-answer study (tests/test_analysis.py)


def test_baseline_sensitivity_reproduces_original_and_keeps_planted_reversals(tmp_path):
    clean = [0.70, 0.78, 0.80, 0.82]

    def acc(m, c, s):
        if c == -1:
            return clean[m]
        if c == 0:
            return (0.60 if m == 0 else 0.45) - 0.05 * (s - 1)  # ResNet-50 best under Gaussian noise
        return clean[m] - 0.08 * s

    cfg = fake_study(tmp_path, acc)
    _, summary = run_analysis(cfg)
    sens = baseline_analysis(cfg, tmp_path / "ext")
    original = pd.read_csv(tmp_path / "results" / "tables" / "h1_pairwise_reversals.csv")
    mine = pd.read_csv(tmp_path / "ext" / "sensitivity_h1_stratified_vs_image.csv")
    assert np.allclose(mine["p_holm_image"], original["p_holm"])          # image scheme = the original analysis
    assert sens["H1"]["image"] == summary["H1"]["verdict"] == sens["H1"]["stratified"] == "contradicted"
    assert sorted(map(tuple, sens["H1"]["reversals_stratified"])) == sorted(map(tuple, summary["H1"]["significant_reversals"]))
    assert sens["all_verdicts_unchanged"]
    for f in ("retention_and_intervals.csv", "severity_slopes.csv", "cross_model_agreement.csv",
              "hardest_classes_all_models.csv", "summary.json"):
        assert (tmp_path / "ext" / f).exists(), f


def write_v2_run(pred_root, run_id, group, seed, accuracy_of, difficulty, subset, conditions):
    """accuracy_of(corruption, severity) -> target accuracy. Images with difficulty < accuracy are right.
    The SAME difficulty is used for every run, so a more accurate run is right on a superset (paired data)."""
    d = pred_root / run_id
    d.mkdir(parents=True)
    (d / "run_info.json").write_text(json.dumps({"run_id": run_id, "group": group, "seed": seed}))
    labels = subset["label"].to_numpy()
    for k, (c, s) in enumerate(conditions):
        ok = difficulty[k] < accuracy_of(c, s)
        pd.DataFrame({"image_id": np.arange(len(subset)), "filename": subset["filename"], "wnid": subset["wnid"],
                      "true_label": labels, "model": run_id, "corruption": c, "severity": s,
                      "pred_label": np.where(ok, labels, (labels + 1) % 1000), "correct": ok.astype(int),
                      "run_id": run_id, "group": group, "seed": seed, "confidence": np.where(ok, 0.9, 0.6),
                      "p_true": np.where(ok, 0.9, 0.05), "sum_p_sq": np.where(ok, 0.82, 0.4),
                      "top5_correct": 1}).to_csv(d / f"{condition_name(c, s)}.csv.gz", index=False)


def test_training_analysis_finds_planted_effects(tmp_path):
    base = load_config()
    _, ext = load_ext_config("configs/extension/full_resnet50.yaml")
    ext = copy.deepcopy(ext)
    ext["out"] = {"predictions_dir": str(tmp_path / "pred"), "results_dir": str(tmp_path / "res"),
                  "experiments_dir": str(tmp_path / "exp")}
    ext["analysis"]["bootstrap_samples"] = 500
    n = 2000
    labels = np.arange(n) // 2
    subset = pd.DataFrame({"filename": [f"ILSVRC2012_val_{i:08d}.JPEG" for i in range(n)],
                           "wnid": [f"n{l:08d}" for l in labels], "label": labels})
    subset.to_csv(tmp_path / "subset.csv", index=False)
    base["paths"]["subset_csv"] = str(tmp_path / "subset.csv")
    conditions = list_conditions(base)
    difficulty = np.random.default_rng(0).random((len(conditions), n))
    seen = ext["split"]["seen"]

    def A(c, s): return 0.75 if c == "clean" else 0.40
    def B(c, s): return 0.76 if c == "clean" else (0.55 - 0.05 * s if c in seen else 0.45)
    def C(c, s): return 0.76 if c == "clean" else (0.65 - 0.02 * s if c in seen else 0.45)  # better ONLY on seen

    write_v2_run(tmp_path / "pred", "A_pretrained", "A_pretrained", -1, A, difficulty, subset, conditions)
    for seed in range(3):
        write_v2_run(tmp_path / "pred", f"B_standard_s{seed}", "B_standard", seed, B, difficulty, subset, conditions)
        write_v2_run(tmp_path / "pred", f"C_corruption_aware_s{seed}", "C_corruption_aware", seed, C, difficulty,
                     subset, conditions)
    d = training_analysis(base, ext)
    assert d["label"] == "confirmatory" and d["seeds"] == {"A_pretrained": 1, "B_standard": 3, "C_corruption_aware": 3}
    assert d["E1_seen"]["verdict"] == "supported" and d["E1_seen"]["practically_meaningful"]
    assert abs(d["E1_seen"]["estimate_pts"] - 19.0) < 1.5           # planted: 59% vs 40% on average
    assert d["E2_clean"]["verdict"] == "no meaningful clean cost"    # identical clean predictions
    assert d["E3_heldout_type"]["verdict"] == "not supported" and d["E3_heldout_type"]["estimate_pts"] == 0
    assert d["E4_heldout_family"]["verdict"] == "not supported"
    assert d["E5_seen_slope"]["verdict"] == "supported"              # planted slopes -2 vs -5 pts per step
    assert abs(d["E5_seen_slope"]["estimate_pts"] - 3.0) < 0.5
    fam = pd.read_csv(tmp_path / "res" / "comparison_families.csv")
    assert set(fam["family"]) == {"P", "S1", "S2", "S4"}             # S3 only exists when D was run
    assert fam.groupby("family").size().to_dict() == {"P": 4, "S1": 4, "S2": 4, "S4": 3}
    seeds = pd.read_csv(tmp_path / "res" / "seed_variation.csv")
    assert (seeds.loc[seeds["group"] == "B_standard", "sd"] == 0).all()  # identical seeds -> no seed variation
    for f in ("main_table.csv", "calibration.csv", "failure_vs_A.csv", "class_changes_C_vs_B.csv",
              "failure_examples.csv", "family_P_stratified_sensitivity.csv"):
        assert (tmp_path / "res" / f).exists(), f
    calib = pd.read_csv(tmp_path / "res" / "calibration.csv")
    assert calib["ece_pct"].between(0, 100).all() and (calib["brier"] >= 0).all()


def test_grad_cam_shape_range_and_frozen_model():
    torch.manual_seed(0)
    model = build_model({"arch": "resnet18", "weights": None}).requires_grad_(False)  # frozen still works
    x = torch.randn(2, 3, 224, 224)
    cam = grad_cam(model, model.layer4, x, [3, 7])
    assert cam.shape == (2, 224, 224) and cam.min() >= 0 and torch.isclose(cam.flatten(1).max(1).values, torch.ones(2)).all()
    assert not torch.allclose(cam[0], grad_cam(model, model.layer4, x[:1], [500])[0])  # depends on the class explained


def test_end_to_end_synthetic_pipeline_on_cpu(tmp_path):
    """Tiny dataset -> train B and C one seed -> checkpoint -> reload -> 31-condition predictions -> metrics ->
    summary. The numbers are meaningless; the test checks that every stage produces what the next stage reads."""
    base, ext, run_dirs, decisions = sp.run(tmp_path, groups=("B_standard", "C_corruption_aware"), seeds=(0,))
    assert decisions["label"].startswith("exploratory")
    assert all((d / "checkpoints" / "final.pt").exists() for d in run_dirs)
    preds = sorted(p.name for p in (tmp_path / "predictions").iterdir())
    assert preds == ["A_pretrained", "B_standard_s0", "C_corruption_aware_s0"]
    assert all(len(list((tmp_path / "predictions" / p).glob("*.csv.gz"))) == 31 for p in preds)
    main = pd.read_csv(tmp_path / "results_extension" / "main_table.csv")
    assert {"A_pretrained", "B_standard", "C_corruption_aware"} <= set(main["name"])
    assert Path(tmp_path / "results_extension" / "summary.json").exists()
