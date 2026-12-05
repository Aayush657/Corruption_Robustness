"""Extension analysis. Everything is computed from saved prediction files; no model is run. From the repository root:

  python -m src.extension.analysis baseline                                            # runs on the ORIGINAL predictions
  python -m src.extension.analysis training --config configs/extension/full_resnet50.yaml  # needs extension predictions

baseline  -> results/extension/baseline/   sensitivity + descriptive additions to the original study (§8 of
             extension_methodology.md); the original results/ folder is never written.
training  -> <results_dir>/                the pre-declared comparison families P, S1-S4 and decisions E1-E5,
             calibration, agreement / fixed / broken images, class changes, seed variation.
Percentages and percentage points (pts) in every table; fractions in the code.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torchvision

from src import metrics as mt
from src.analysis import jaccard, test_h1, test_h2, test_h3
from src.bootstrap import bootstrap_accuracy, bootstrap_counts, percentile_ci
from src.common import ROOT, condition_name, list_conditions, load_config, path, prediction_file
from src.extension import metrics as xm
from src.extension.stats import family_table, seed_summary, stratified_counts

CATEGORIES = ("clean", "seen", "heldout_type", "heldout_family")


def ci_pct(samples):
    lo, hi = percentile_ci(samples)
    return 100 * lo, 100 * hi


# ====================================================================== part 1: the original study
def load_pred_labels(pred_dir, model_names, conditions, subset):
    """pred_label[model, condition, image] in subset order (the original files, read-only)."""
    position = {f: i for i, f in enumerate(subset["filename"])}
    pred = np.zeros((len(model_names), len(conditions), len(subset)), dtype=np.int16)
    for k, (c, s) in enumerate(conditions):
        df = pd.read_csv(prediction_file(pred_dir, f"{condition_name(c, s)}.csv"))
        for m, model in enumerate(model_names):
            rows = df[df["model"] == model]
            pred[m, k, rows["filename"].map(position).to_numpy()] = rows["pred_label"].to_numpy()
    return pred


def baseline_analysis(cfg, out_dir, stratified_seed=3):
    """(a) Class-stratified bootstrap re-run of H1-H3 with the ORIGINAL test functions (sensitivity only);
    (b) descriptive additions: retention, severity slopes, cross-model agreement, hardest classes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names, corruptions, severities = list(cfg["models"]), list(cfg["corruptions"]), list(cfg["severities"])
    conditions, alpha = list_conditions(cfg), cfg["analysis"]["alpha"]
    subset = pd.read_csv(path(cfg, "subset_csv"))
    correct = mt.load_correctness(path(cfg, "predictions_dir"), names, conditions, subset)
    B = cfg["analysis"]["bootstrap_samples"]
    A = mt.accuracy(correct)
    A0, Acs = mt.split_clean_corrupted(A, len(corruptions), len(severities))
    Abar = mt.per_corruption_accuracy(Acs)

    results = {}
    for scheme, counts in (("image", bootstrap_counts(len(subset), B, cfg["analysis"]["bootstrap_seed"])),
                           ("class_stratified", stratified_counts(subset["label"], B, stratified_seed))):
        Ab = bootstrap_accuracy(correct, counts)
        A0b, Acsb = mt.split_clean_corrupted(Ab, len(corruptions), len(severities))
        h1, v1 = test_h1(A0, Abar, A0b, mt.per_corruption_accuracy(Acsb), names, corruptions, alpha)
        _, h2 = test_h2(A0, Acs, A0b, Acsb, severities)
        h3, v3, _ = test_h3(A0, Acs, A0b, Acsb, names, corruptions, alpha)
        results[scheme] = {"h1": h1, "h1_verdict": v1, "h2": h2, "h3": h3, "h3_verdict": v3, "Ab": Ab}

    img, strat = results["image"], results["class_stratified"]
    keys = ["model_f", "model_g", "corruption", "delta0", "delta_c"]
    h1 = img["h1"][keys].copy()
    for tag, r in (("image", img), ("strat", strat)):
        h1[f"ci_lo_{tag}"], h1[f"ci_hi_{tag}"] = r["h1"]["delta_c_lo"], r["h1"]["delta_c_hi"]
        h1[f"p_holm_{tag}"], h1[f"significant_reversal_{tag}"] = r["h1"]["p_holm"], r["h1"]["significant_reversal"]
    h1["ci_width_ratio_strat_over_image"] = (h1["ci_hi_strat"] - h1["ci_lo_strat"]) / (h1["ci_hi_image"] - h1["ci_lo_image"])
    h1.round(5).to_csv(out_dir / "sensitivity_h1_stratified_vs_image.csv", index=False)

    def reversals(r):
        return sorted(r["h1"].loc[r["h1"]["significant_reversal"], ["model_f", "model_g", "corruption"]].values.tolist())

    sensitivity = {
        "note": "Sensitivity analysis only. The original image-level results remain the reported results.",
        "bootstrap_samples": B, "image_seed": cfg["analysis"]["bootstrap_seed"], "stratified_seed": stratified_seed,
        "H1": {"image": img["h1_verdict"], "stratified": strat["h1_verdict"],
               "reversals_image": reversals(img), "reversals_stratified": reversals(strat),
               "median_ci_width_ratio": float(h1["ci_width_ratio_strat_over_image"].median())},
        "H2": {"image": img["h2"], "stratified": strat["h2"]},
        "H3": {"image": img["h3_verdict"], "stratified": strat["h3_verdict"],
               "significant_stratified": strat["h3"].loc[strat["h3"]["other_significantly_smaller_drop"],
                                                         ["other_model", "corruption"]].values.tolist()},
    }
    sensitivity["all_verdicts_unchanged"] = (img["h1_verdict"] == strat["h1_verdict"] and
                                             reversals(img) == reversals(strat) and
                                             img["h2"]["verdict"] == strat["h2"]["verdict"] and
                                             img["h3_verdict"] == strat["h3_verdict"])

    # clean and mCA intervals under both schemes, side by side
    rows = []
    for m, name in enumerate(names):
        row = {"model": name, "clean_pct": 100 * A0[m], "mCA_pct": 100 * Abar[m].mean(),
               "retention_pct": 100 * xm.retention(A0[m], Abar[m].mean())}
        for tag, r in (("image", img), ("strat", strat)):
            A0b, Acsb = mt.split_clean_corrupted(r["Ab"], len(corruptions), len(severities))
            row[f"clean_lo_{tag}"], row[f"clean_hi_{tag}"] = ci_pct(A0b[:, m])
            mcab = Acsb[:, m].mean(axis=(-2, -1))
            row[f"mCA_lo_{tag}"], row[f"mCA_hi_{tag}"] = ci_pct(mcab)
            row[f"retention_lo_{tag}"], row[f"retention_hi_{tag}"] = ci_pct(xm.retention(A0b[:, m], mcab))
        rows.append(row)
    pd.DataFrame(rows).round(2).to_csv(out_dir / "retention_and_intervals.csv", index=False)

    # severity slopes (pts per severity step), image-level bootstrap interval
    A0b, Acsb = mt.split_clean_corrupted(img["Ab"], len(corruptions), len(severities))
    slope, slope_b = xm.severity_slope(Acs), xm.severity_slope(Acsb)
    rows = [{"model": n, "corruption": c, "slope_pts_per_step": 100 * slope[m, k],
             "ci_lo": ci_pct(slope_b[:, m, k])[0], "ci_hi": ci_pct(slope_b[:, m, k])[1]}
            for m, n in enumerate(names) for k, c in enumerate(corruptions)]
    pd.DataFrame(rows).round(3).to_csv(out_dir / "severity_slopes.csv", index=False)

    # cross-model prediction agreement (same class predicted), mean over the 30 corrupted conditions
    pred = load_pred_labels(path(cfg, "predictions_dir"), names, conditions, subset)
    rows = []
    for f, g in itertools.combinations(range(len(names)), 2):
        same = (pred[f] == pred[g]).mean(axis=-1)  # per condition
        both_wrong_same = ((pred[f] == pred[g]) & ~correct[f]).mean(axis=-1)
        rows.append({"model_f": names[f], "model_g": names[g], "agreement_clean_pct": 100 * same[0],
                     "agreement_corrupted_pct": 100 * same[1:].mean(),
                     "same_wrong_class_clean_pct": 100 * both_wrong_same[0],
                     "same_wrong_class_corrupted_pct": 100 * both_wrong_same[1:].mean()})
    pd.DataFrame(rows).round(2).to_csv(out_dir / "cross_model_agreement.csv", index=False)

    # hardest classes under corruption for ALL four models (descriptive; only 10 images per class)
    categories = torchvision.models.ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    per_class = pd.DataFrame({"label": subset["label"]})
    for m, n in enumerate(names):
        per_class[n] = correct[m, 1:].mean(axis=0)
    per_class = per_class.groupby("label").mean() * 100
    per_class["best_model_corrupted_pct"] = per_class[names].max(axis=1)  # even the best of the four is this low
    hardest = per_class.sort_values(["best_model_corrupted_pct"], kind="stable").head(15).round(2).reset_index()
    hardest.insert(1, "class_name", [categories[i] for i in hardest["label"]])
    hardest.to_csv(out_dir / "hardest_classes_all_models.csv", index=False)

    (out_dir / "summary.json").write_text(json.dumps(sensitivity, indent=2))
    return sensitivity


# ====================================================================== part 2: the training extension
def find_runs(pred_root):
    """Every folder in predictions/extension/ with a run_info.json, grouped as {group: [run_info, ...]}."""
    runs = {}
    for info_file in sorted(Path(pred_root).glob("*/run_info.json")):
        info = json.loads(info_file.read_text())
        info["dir"] = info_file.parent
        runs.setdefault(info["group"], []).append(info)
    return runs


def load_v2(run_dir, conditions, subset, columns=("pred_label", "confidence", "p_true", "sum_p_sq", "top5_correct")):
    """Extra v2 columns as arrays (conditions, images) in subset order."""
    position = {f: i for i, f in enumerate(subset["filename"])}
    out = {c: np.zeros((len(conditions), len(subset))) for c in columns}
    for k, (c, s) in enumerate(conditions):
        df = pd.read_csv(prediction_file(run_dir, f"{condition_name(c, s)}.csv"))
        idx = df["filename"].map(position).to_numpy()
        for col in columns:
            out[col][k, idx] = df[col].to_numpy()
    return out


def training_analysis(base, ext):
    a = ext["analysis"]
    split, corruptions, severities = ext["split"], list(base["corruptions"]), list(base["severities"])
    conditions = list_conditions(base)
    subset = pd.read_csv(path(base, "subset_csv"))
    runs = find_runs(ROOT / ext["out"]["predictions_dir"])
    for needed in ("A_pretrained", "B_standard", "C_corruption_aware"):
        assert needed in runs, f"no predictions for {needed} in {ext['out']['predictions_dir']}"
    out_dir = ROOT / ext["out"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    order = [r for g in sorted(runs) for r in runs[g]]                      # A, B..., C..., D...
    run_ids = [r["run_id"] for r in order]
    correct = np.concatenate([mt.load_correctness(r["dir"], [r["run_id"]], conditions, subset) for r in order])
    extra = {r["run_id"]: load_v2(r["dir"], conditions, subset) for r in order}
    members = {g: [run_ids.index(r["run_id"]) for r in rs] for g, rs in runs.items()}
    n_seeds = {g: len(v) for g, v in members.items()}
    label = "confirmatory" if min(n_seeds["B_standard"], n_seeds["C_corruption_aware"]) >= 3 else "exploratory (fewer than 3 seeds)"

    def quantities(A):
        """A: (..., runs, 31) -> {group: {quantity: (...)}} with group value = mean over that group's seeds."""
        A0, Acs = mt.split_clean_corrupted(A, len(corruptions), len(severities))
        per_run = {"clean": A0, **xm.category_means(Acs, corruptions, split),
                   **{f"slope_{k}": v for k, v in xm.category_slopes(Acs, corruptions, split).items()},
                   **{c: Acs[..., i, :].mean(axis=-1) for i, c in enumerate(corruptions)}}
        return {g: {q: v[..., idx].mean(axis=-1) for q, v in per_run.items()} for g, idx in members.items()}, per_run

    def analyse(counts):
        Ab = bootstrap_accuracy(correct, counts)
        return quantities(mt.accuracy(correct)), quantities(Ab)

    (point, per_run), (boot, _) = analyse(bootstrap_counts(len(subset), a["bootstrap_samples"], a["bootstrap_seed"]))

    # --- the pre-declared families (extension_methodology.md §8). Nothing else is tested.
    def contrasts(pairs, qs, pt, bt):
        p = {f"{x}-{y}:{q}": pt[x][q] - pt[y][q] for x, y in pairs for q in qs}
        s = {f"{x}-{y}:{q}": bt[x][q] - bt[y][q] for x, y in pairs for q in qs}
        return p, s

    B_, C_, A_, D_ = "B_standard", "C_corruption_aware", "A_pretrained", "D_augmix"
    families = {"P": ([(C_, B_)], CATEGORIES), "S1": ([(B_, A_)], CATEGORIES), "S2": ([(C_, A_)], CATEGORIES),
                "S4": ([(C_, B_)], ("slope_seen", "slope_heldout_type", "slope_heldout_family"))}
    if D_ in runs:
        families["S3"] = ([(D_, B_), (D_, C_)], CATEGORIES)
    tables = []
    for fam, (pairs, qs) in families.items():
        t = family_table(*contrasts(pairs, qs, point, boot), alpha=a["alpha"])
        t.insert(0, "family", fam)
        tables.append(t)
    fam_table = pd.concat(tables, ignore_index=True)
    for col in ("estimate", "ci_lo", "ci_hi"):
        fam_table[col] *= 100  # percentage points
    fam_table.round(4).to_csv(out_dir / "comparison_families.csv", index=False)

    # --- decisions E1-E5 (rules fixed in §8 before results)
    def row(fam, contrast):
        return fam_table[(fam_table["family"] == fam) & (fam_table["contrast"] == contrast)].iloc[0]

    def superiority(r):
        verdict = "supported" if r["estimate"] > 0 and r["significant"] else "not supported"
        meaningful = bool(r["estimate"] >= a["practical_effect_pts"])
        return {"verdict": verdict, "practically_meaningful": meaningful and verdict == "supported",
                "estimate_pts": r["estimate"], "ci_pts": [r["ci_lo"], r["ci_hi"]], "p_holm": r["p_holm"]}

    clean = row("P", f"{C_}-{B_}:clean")
    margin = a["clean_noninferiority_margin_pts"]
    e2 = ("clean trade-off" if clean["estimate"] < 0 and clean["significant"] else
          "no meaningful clean cost" if clean["ci_lo"] > -margin else "inconclusive")
    decisions = {"label": label, "seeds": n_seeds,
                 "E1_seen": superiority(row("P", f"{C_}-{B_}:seen")),
                 "E2_clean": {"verdict": e2, "estimate_pts": clean["estimate"], "ci_pts": [clean["ci_lo"], clean["ci_hi"]],
                              "p_holm": clean["p_holm"], "margin_pts": margin},
                 "E3_heldout_type": superiority(row("P", f"{C_}-{B_}:heldout_type")),
                 "E4_heldout_family": superiority(row("P", f"{C_}-{B_}:heldout_family")),
                 "E5_seen_slope": superiority(row("S4", f"{C_}-{B_}:slope_seen"))}
    decisions["E5_seen_slope"].pop("practically_meaningful")

    # --- sensitivity: family P with the class-stratified bootstrap
    (_, _), (boot_s, _) = analyse(stratified_counts(subset["label"], a["bootstrap_samples"], a["bootstrap_seed"]))
    sens = family_table(*contrasts([(C_, B_)], CATEGORIES, point, boot_s), alpha=a["alpha"])
    for col in ("estimate", "ci_lo", "ci_hi"):
        sens[col] *= 100
    sens.round(4).to_csv(out_dir / "family_P_stratified_sensitivity.csv", index=False)

    # --- main table: every run and every group mean, with image-bootstrap CIs for the group means
    qs = ["clean", *corruptions, "seen", "heldout_type", "heldout_family", "mca6"]
    rows = [{"name": rid, "kind": "run", **{q: 100 * per_run[q][i] for q in qs}} for i, rid in enumerate(run_ids)]
    for g in members:
        r = {"name": g, "kind": f"group mean ({n_seeds[g]} seed(s))", **{q: 100 * point[g][q] for q in qs}}
        for q in ("clean", "seen", "heldout_type", "heldout_family", "mca6"):
            r[f"{q}_lo"], r[f"{q}_hi"] = ci_pct(boot[g][q])
        r["retention"] = 100 * point[g]["mca6"] / point[g]["clean"] if point[g]["clean"] > 0 else np.nan
        rows.append(r)
    pd.DataFrame(rows).round(2).to_csv(out_dir / "main_table.csv", index=False)

    # --- seed variation (training-run uncertainty, separate from the bootstrap)
    rows = [{"group": g, "quantity": q, **seed_summary({run_ids[i]: 100 * per_run[q][i] for i in idx})}
            for g, idx in members.items() for q in ("clean", "seen", "heldout_type", "heldout_family", "mca6")]
    pd.DataFrame(rows).round(3).to_csv(out_dir / "seed_variation.csv", index=False)

    # --- calibration and top-5 per run and category (descriptive)
    cat_conditions = {"clean": [0]}
    for cat in ("seen", "heldout_type", "heldout_family"):
        cat_conditions[cat] = [k for k, (c, s) in enumerate(conditions) if c in split[cat]]
    rows = []
    for i, rid in enumerate(run_ids):
        e = extra[rid]
        for cat, ks in cat_conditions.items():
            conf, ok = e["confidence"][ks].ravel(), correct[i, ks].ravel()
            rows.append({"run_id": rid, "category": cat, "top1_pct": 100 * ok.mean(),
                         "top5_pct": 100 * e["top5_correct"][ks].mean(), "mean_confidence_pct": 100 * conf.mean(),
                         "ece_pct": 100 * xm.expected_calibration_error(conf, ok, a["ece_bins"]),
                         "nll": xm.negative_log_likelihood(e["p_true"][ks]),
                         "brier": xm.brier_score(e["p_true"][ks], e["sum_p_sq"][ks])})
    pd.DataFrame(rows).round(4).to_csv(out_dir / "calibration.csv", index=False)

    # --- failure behaviour vs the frozen model A (RQ6, descriptive)
    a_idx = members[A_][0]
    rows = []
    for i, rid in enumerate(run_ids):
        if i == a_idx:
            continue
        for cat, ks in cat_conditions.items():
            fixed, broken = xm.fixed_and_broken(correct[a_idx, ks], correct[i, ks])
            rows.append({"run_id": rid, "category": cat,
                         "agreement_with_A_pct": 100 * xm.agreement(extra[rid]["pred_label"][ks],
                                                                   extra[run_ids[a_idx]]["pred_label"][ks]),
                         "fixed_pct": 100 * fixed, "broken_pct": 100 * broken,
                         "error_jaccard_with_A": np.nanmean([jaccard(~correct[a_idx, k], ~correct[i, k]) for k in ks])})
    pd.DataFrame(rows).round(3).to_csv(out_dir / "failure_vs_A.csv", index=False)

    # --- classes: corrupted accuracy per class, C minus B (descriptive; 10 images per class)
    categories = torchvision.models.ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    df = pd.DataFrame({"label": subset["label"]})
    for g, idx in members.items():
        df[g] = correct[idx][:, 1:].mean(axis=(0, 1))
    cls = df.groupby("label").mean() * 100
    cls["C_minus_B_pts"] = cls[C_] - cls[B_]
    cls.insert(0, "class_name", [categories[i] for i in cls.index])
    ranked = cls.sort_values(["C_minus_B_pts", "class_name"])
    pd.concat([ranked.head(10).assign(direction="largest decrease"), ranked.tail(10).assign(direction="largest increase")]) \
        .round(2).reset_index().to_csv(out_dir / "class_changes_C_vs_B.csv", index=False)

    # --- example images for the failure-analysis figure, chosen by a fixed rule (no hand-picking):
    # severity-3 conditions, first 4 images by subset order in each category.
    rows = []
    b_ok, c_ok = correct[members[B_]].all(axis=0), correct[members[C_]].all(axis=0)
    b_bad, c_bad = (~correct[members[B_]]).all(axis=0), (~correct[members[C_]]).all(axis=0)
    a_ok = correct[a_idx]
    for k, (c, s) in enumerate(conditions):
        if s != 3:
            continue
        for kind, mask in (("fixed_by_C", c_ok[k] & b_bad[k] & ~a_ok[k]), ("broken_by_C", c_bad[k] & b_ok[k]),
                           ("wrong_for_all", c_bad[k] & b_bad[k] & ~a_ok[k])):
            for i in np.flatnonzero(mask)[:4]:
                rows.append({"kind": kind, "corruption": c, "severity": s, "image_index": int(i),
                             "filename": subset["filename"][i], "wnid": subset["wnid"][i], "true_label": int(subset["label"][i]),
                             **{f"pred_{rid}": int(extra[rid]["pred_label"][k, i]) for rid in run_ids},
                             **{f"conf_{rid}": round(float(extra[rid]["confidence"][k, i]), 4) for rid in run_ids}})
    pd.DataFrame(rows).to_csv(out_dir / "failure_examples.csv", index=False)

    (out_dir / "summary.json").write_text(json.dumps(decisions, indent=2, default=float))
    return decisions


def main():
    from src.extension.config import load_ext_config
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["baseline", "training"])
    parser.add_argument("--config", default="configs/extension/full_resnet50.yaml")
    args = parser.parse_args()
    if args.part == "baseline":
        summary = baseline_analysis(load_config(), ROOT / "results/extension/baseline")
    else:
        summary = training_analysis(*load_ext_config(args.config))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
