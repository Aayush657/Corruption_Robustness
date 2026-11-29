"""End-to-end check of the hypothesis tests on synthetic predictions with a planted answer.
Run from the repository root:  python -m pytest -q"""
import json

import numpy as np
import pandas as pd

from src.analysis import run_analysis
from src.common import condition_name, list_conditions, load_config

N_PER_CLASS = 2  # 2,000 synthetic images keeps the test fast


def fake_study(tmp_path, accuracy_of):
    """Write a subset and 31 prediction files. accuracy_of(model_index, corruption_index, severity)
    gives the target accuracy (corruption_index = -1 for clean). Within one condition all models
    share one 'difficulty' per image, so a more accurate model is right on a superset of images."""
    cfg = load_config()
    cfg["paths"].update(subset_csv=str(tmp_path / "subset.csv"), predictions_dir=str(tmp_path / "pred"),
                        results_dir=str(tmp_path / "results"))
    n = 1000 * N_PER_CLASS
    labels = np.arange(n) // N_PER_CLASS
    subset = pd.DataFrame({"filename": [f"ILSVRC2012_val_{i:08d}.JPEG" for i in range(n)],
                           "wnid": [f"n{l:08d}" for l in labels], "label": labels})
    subset.to_csv(tmp_path / "subset.csv", index=False)
    (tmp_path / "pred").mkdir()
    rng = np.random.default_rng(0)
    corruptions = list(cfg["corruptions"])
    for corruption, severity in list_conditions(cfg):
        difficulty = rng.random(n)
        c = -1 if corruption == "clean" else corruptions.index(corruption)
        frames = []
        for m, model in enumerate(cfg["models"]):
            correct = difficulty < accuracy_of(m, c, severity)
            frames.append(pd.DataFrame({"image_id": np.arange(n), "filename": subset["filename"],
                                        "wnid": subset["wnid"], "true_label": labels, "model": model,
                                        "corruption": corruption, "severity": severity,
                                        "pred_label": np.where(correct, labels, (labels + 1) % 1000),
                                        "correct": correct.astype(int)}))
        pd.concat(frames).to_csv(tmp_path / "pred" / f"{condition_name(corruption, severity)}.csv", index=False)
    return cfg


# model order in config.yaml: resnet50, vit_b_16, swin_t, convnext_tiny
def test_planted_reversals_are_found(tmp_path):
    clean = [0.70, 0.78, 0.80, 0.82]

    def acc(m, c, s):
        if c == -1:
            return clean[m]
        if c == 0:                       # gaussian noise: ResNet-50 beats everyone at every severity
            return (0.60 if m == 0 else 0.45) - 0.05 * (s - 1)
        if c == 1 and m == 0 and s >= 4:  # defocus blur: ResNet-50 jumps ahead at severities 4-5 only
            return 0.60
        return clean[m] - 0.08 * s       # everything else keeps the clean order

    cfg = fake_study(tmp_path, acc)
    main, summary = run_analysis(cfg)
    reversals = {tuple(r) for r in summary["H1"]["significant_reversals"]}
    for other in ["vit_b_16", "swin_t", "convnext_tiny"]:
        assert (other, "resnet50", "gaussian_noise") in reversals
    assert all("resnet50" in r for r in reversals)          # no false reversal between the other models
    assert summary["H1"]["verdict"] == "contradicted" and summary["H1"]["clean_ties"] == []
    # H2: sign changes per severity are 3, 3, 3, 6, 6 -> N_high - N_low = 3, interval above 0
    assert summary["H2"]["N_low"] == 3 and summary["H2"]["N_high"] == 6
    assert summary["H2"]["verdict"] == "supported"
    # H3: ConvNeXt-T is the most accurate on clean, but ResNet-50 loses a smaller share under noise
    assert summary["H3"]["top_model"] == "convnext_tiny" and summary["H3"]["verdict"] == "contradicted"
    assert ["resnet50", "gaussian_noise"] in summary["H3"]["significant"]
    # severity check: the planted jump at defocus severity 3 -> 4 is reported, not hidden
    assert {"model": "resnet50", "corruption": "defocus_blur", "from_severity": 3} in \
        [{k: d[k] for k in ("model", "corruption", "from_severity")} for d in summary["sanity_non_monotone_severity"]]
    assert max(summary["sanity_shuffled_label_accuracy"].values()) < 0.01
    assert list(main["model"]) == list(cfg["models"]) and main["clean_pct"].is_monotonic_increasing
    tables = sorted(p.name for p in (tmp_path / "results" / "tables").glob("*.csv"))
    assert len(tables) == 11, tables  # preprocessing_check.csv needs official-transform predictions


def test_no_reversal_and_clean_tie(tmp_path):
    clean = [0.70, 0.80, 0.80, 0.82]  # ViT-B/16 and Swin-T identical on clean -> a clean tie
    cfg = fake_study(tmp_path, lambda m, c, s: clean[m] if c == -1 else clean[m] - 0.08 * s)
    _, summary = run_analysis(cfg)
    assert summary["H1"]["clean_ties"] == [["vit_b_16", "swin_t"]]
    assert summary["H1"]["n_tests"] == 30            # 5 resolved pairs x 6 corruptions
    assert summary["H1"]["verdict"] == "supported" and summary["H1"]["significant_reversals"] == []
    assert summary["H2"]["verdict"] == "inconclusive"  # no sign changes anywhere: interval is [0, 0]
    assert summary["H3"]["verdict"] == "supported"
    h1 = pd.read_csv(tmp_path / "results" / "tables" / "h1_pairwise_reversals.csv")
    assert h1.loc[h1["clean_tie"], "p_holm"].isna().all()  # ties are excluded from the Holm family
    json.loads((tmp_path / "results" / "summary.json").read_text())


def test_reproduce_one_command(tmp_path):
    """Check 17 (on synthetic data): checksums -> tables -> figures -> main table; tampering is caught."""
    import pytest

    import reproduce
    from src.inference import write_manifest

    clean = [0.70, 0.78, 0.80, 0.82]
    cfg = fake_study(tmp_path, lambda m, c, s: clean[m] if c == -1 else clean[m] - 0.08 * s)
    write_manifest(tmp_path / "pred")
    main, summary = reproduce.main(cfg)
    assert len(main) == 4 and summary["H1"]["verdict"] == "supported"
    graphs = sorted(p.name for p in (tmp_path / "results" / "graphs").glob("*.png"))
    assert graphs == ["h1_pairwise_differences.png", "h2_sign_changes_by_severity.png",
                      "relative_drop_by_family.png", "severity_curves.png"]
    with open(tmp_path / "pred" / "clean_0.csv", "a") as f:  # change one prediction file
        f.write("\n")
    with pytest.raises(AssertionError, match="checksum"):
        reproduce.main(cfg)
