"""Hypothesis tests (H1-H3) and the ablation / error-analysis tables (phases 4-6).
Everything is computed from the saved prediction files; no model is run. From the repository root:

  python -m src.analysis      -> results/tables/*.csv and results/summary.json

Decision numbers (A1, A2, ...) refer to documentation/methodology.md §4, fixed before results.
Accuracies in the tables are percentages; differences and drops are percentage points.
"""
import itertools
import json

import numpy as np
import pandas as pd
import torchvision

from src import metrics as mt
from src.bootstrap import bootstrap_accuracy, bootstrap_counts, bootstrap_p_value, holm, percentile_ci
from src.common import list_conditions, load_config, path, prediction_file


def oriented_pairs(A0):
    """The 6 model pairs (f, g) with f = higher point-estimate matched-clean accuracy (A1)."""
    return [(i, j) if A0[i] >= A0[j] else (j, i) for i, j in itertools.combinations(range(len(A0)), 2)]


def test_h1(A0, Abar, A0b, Abarb, names, corruptions, alpha):
    """H1 (primary): clean orderings are preserved under every corruption.
    A0 (models,), Abar (models, corruptions) = severity-averaged accuracy; *b = bootstrap samples."""
    rows = []
    for f, g in oriented_pairs(A0):
        d0, d0b = A0[f] - A0[g], A0b[:, f] - A0b[:, g]
        lo0, hi0 = percentile_ci(d0b)
        for c, corruption in enumerate(corruptions):
            dc, dcb = Abar[f, c] - Abar[g, c], Abarb[:, f, c] - Abarb[:, g, c]
            lo, hi = percentile_ci(dcb)
            rows.append({"model_f": names[f], "model_g": names[g], "corruption": corruption,
                         "delta0": d0, "delta0_lo": lo0, "delta0_hi": hi0,
                         "clean_tie": bool(lo0 <= 0 <= hi0),                     # A2
                         "delta_c": dc, "delta_c_lo": lo, "delta_c_hi": hi,
                         "p": bootstrap_p_value(dcb)})
    df = pd.DataFrame(rows)
    tested = ~df["clean_tie"]
    df["p_holm"] = np.nan
    df.loc[tested, "p_holm"] = holm(df.loc[tested, "p"])                          # A3: one Holm family
    df["reversal_point_estimate"] = df["delta_c"] * df["delta0"] < 0
    df["significant_reversal"] = tested & df["reversal_point_estimate"] & (df["p_holm"] < alpha)
    verdict = "contradicted" if df["significant_reversal"].any() else "supported"
    return df, verdict


def h2_counts(A0, Acs, pairs):
    """Number of pair-corruption combinations whose sign differs from clean, at each severity.
    Works on point estimates (models,) / (models, C, S) and on bootstrap samples (B, ...) alike."""
    counts = 0
    for f, g in pairs:
        d0 = A0[..., f] - A0[..., g]
        dcs = Acs[..., f, :, :] - Acs[..., g, :, :]
        counts = counts + (dcs * d0[..., None, None] < 0).sum(axis=-2)  # strictly opposite signs (A4)
    return counts  # (..., severities)


def test_h2(A0, Acs, A0b, Acsb, severities):
    """H2 (secondary): ordering changes are more frequent at high severity (A4).
    The whole statistic, including the clean sign, is recomputed in every bootstrap sample."""
    pairs = oriented_pairs(A0)
    low = [severities.index(s) for s in (1, 2)]
    high = [severities.index(s) for s in (4, 5)]
    counts, counts_b = h2_counts(A0, Acs, pairs), h2_counts(A0b, Acsb, pairs)
    diff = counts[high].mean() - counts[low].mean()
    diff_b = counts_b[:, high].mean(axis=1) - counts_b[:, low].mean(axis=1)
    lo, hi = percentile_ci(diff_b)
    verdict = "supported" if lo > 0 else "contradicted" if hi < 0 else "inconclusive"
    clo, chi = percentile_ci(counts_b)
    table = pd.DataFrame({"severity": severities, "sign_changes": counts, "ci_lo": clo, "ci_hi": chi,
                          "of_combinations": len(pairs) * Acs.shape[-2]})
    result = {"N_low": float(counts[low].mean()), "N_high": float(counts[high].mean()),
              "N_high_minus_N_low": float(diff), "ci": [float(lo), float(hi)], "verdict": verdict}
    return table, result


def test_h3(A0, Acs, A0b, Acsb, names, corruptions, alpha):
    """H3 (secondary): the model with the highest matched-clean accuracy also has the smallest
    severity-averaged relative drop on every corruption (A5). Holm over 3 models x 6 corruptions."""
    R = mt.relative_drop(A0, Acs).mean(axis=-1)       # (models, corruptions)
    Rb = mt.relative_drop(A0b, Acsb).mean(axis=-1)    # (B, models, corruptions)
    top = int(np.argmax(A0))
    rows = []
    for c, corruption in enumerate(corruptions):
        for g in range(len(names)):
            if g == top:
                continue
            d, db = R[top, c] - R[g, c], Rb[:, top, c] - Rb[:, g, c]
            lo, hi = percentile_ci(db)
            rows.append({"top_model": names[top], "other_model": names[g], "corruption": corruption,
                         "rel_drop_top": R[top, c], "rel_drop_other": R[g, c],
                         "difference": d, "ci_lo": lo, "ci_hi": hi, "p": bootstrap_p_value(db)})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"])
    df["other_significantly_smaller_drop"] = (df["difference"] > 0) & (df["p_holm"] < alpha)
    verdict = "contradicted" if df["other_significantly_smaller_drop"].any() else "supported"
    return df, verdict, names[top]


def jaccard(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else np.nan


def independent_jaccard(pa, pb):
    """Jaccard expected if two models failed on unrelated images with rates pa and pb (A15)."""
    union = pa + pb - pa * pb
    return pa * pb / union if union else np.nan


def run_analysis(cfg):
    names = list(cfg["models"])
    corruptions = list(cfg["corruptions"])
    severities = list(cfg["severities"])
    conditions = list_conditions(cfg)
    families = cfg["corruptions"]
    alpha = cfg["analysis"]["alpha"]
    subset = pd.read_csv(path(cfg, "subset_csv"))
    pred_dir = path(cfg, "predictions_dir")
    out_dir = path(cfg, "results_dir") / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- data: correctness flags and bootstrap samples (one set of samples for everything)
    correct = mt.load_correctness(pred_dir, names, conditions, subset)          # (M, 31, N)
    counts = bootstrap_counts(len(subset), cfg["analysis"]["bootstrap_samples"], cfg["analysis"]["bootstrap_seed"])
    A, Ab = mt.accuracy(correct), bootstrap_accuracy(correct, counts)
    A0, Acs = mt.split_clean_corrupted(A, len(corruptions), len(severities))
    A0b, Acsb = mt.split_clean_corrupted(Ab, len(corruptions), len(severities))
    Abar, Abarb = mt.per_corruption_accuracy(Acs), mt.per_corruption_accuracy(Acsb)
    alexnet = [cfg["alexnet_err"][c] for c in corruptions]
    ce = mt.corruption_error(Acs, alexnet)                                       # (M, C)
    mce = ce.mean(axis=-1)

    # --- main result table (baseline): clean, per-corruption, mCA, mCE over our 6 corruptions
    lo0, hi0 = percentile_ci(A0b)
    mca, (lom, him) = Abar.mean(-1), percentile_ci(Abarb.mean(-1))
    main = pd.DataFrame({"model": names, "clean_pct": 100 * A0, "clean_lo": 100 * lo0, "clean_hi": 100 * hi0,
                         **{f"{c}_pct": 100 * Abar[:, i] for i, c in enumerate(corruptions)},
                         "mCA_pct": 100 * mca, "mCA_lo": 100 * lom, "mCA_hi": 100 * him,
                         "mCE6_subset": 100 * mce}).round(2)
    main.to_csv(out_dir / "main_results.csv", index=False)
    pd.DataFrame(100 * ce, index=names, columns=corruptions).assign(mCE6_subset=100 * mce).round(2) \
        .rename_axis("model").to_csv(out_dir / "corruption_error.csv")

    # --- hypotheses
    h1, h1_verdict = test_h1(A0, Abar, A0b, Abarb, names, corruptions, alpha)
    h1.to_csv(out_dir / "h1_pairwise_reversals.csv", index=False)
    h2_table, h2 = test_h2(A0, Acs, A0b, Acsb, severities)
    h2_table.to_csv(out_dir / "h2_sign_changes_by_severity.csv", index=False)
    h3, h3_verdict, top = test_h3(A0, Acs, A0b, Acsb, names, corruptions, alpha)
    h3.to_csv(out_dir / "h3_relative_drop.csv", index=False)

    # --- ablation 1 + metrics B-D, H: accuracy, drops and flip rate for every condition
    abs_drop, rel_drop = mt.absolute_drop(A0, Acs), mt.relative_drop(A0, Acs)
    flips = mt.flip_rate(correct).reshape(len(names), len(corruptions), len(severities))
    lo, hi = percentile_ci(Ab)
    rows = []
    for m, name in enumerate(names):
        rows.append({"model": name, "corruption": "clean", "family": "clean", "severity": 0,
                     "acc_pct": 100 * A0[m], "acc_lo": 100 * lo[m, 0], "acc_hi": 100 * hi[m, 0]})
        for c, corruption in enumerate(corruptions):
            for s, severity in enumerate(severities):
                k = 1 + c * len(severities) + s
                rows.append({"model": name, "corruption": corruption, "family": families[corruption],
                             "severity": severity, "acc_pct": 100 * Acs[m, c, s],
                             "acc_lo": 100 * lo[m, k], "acc_hi": 100 * hi[m, k],
                             "abs_drop_pts": 100 * abs_drop[m, c, s], "rel_drop_pct": 100 * rel_drop[m, c, s],
                             "flip_rate_pct": 100 * flips[m, c, s]})
    by_condition = pd.DataFrame(rows).round(3)
    by_condition.to_csv(out_dir / "accuracy_by_condition.csv", index=False)

    # --- ablation 2: families (A13)
    corrupted = by_condition[by_condition["severity"] > 0]
    corrupted.groupby(["model", "family"], sort=False)[["acc_pct", "rel_drop_pct"]].mean().round(2) \
        .to_csv(out_dir / "family_summary.csv")

    # --- ablation 3: largest degradations (A14)
    ranked = corrupted.sort_values(["model", "abs_drop_pts"], ascending=[True, False]).copy()
    ranked["rank"] = ranked.groupby("model").cumcount() + 1
    ranked[["model", "rank", "corruption", "severity", "abs_drop_pts", "rel_drop_pct"]] \
        .to_csv(out_dir / "largest_degradations.csv", index=False)

    # --- ablation 4: do models fail on the same images? (A15)
    rows = []
    for c, corruption in enumerate(corruptions):
        for s, severity in enumerate(severities):
            k = 1 + c * len(severities) + s
            flipped = correct[:, 0, :] & ~correct[:, k, :]
            wrong = ~correct[:, k, :]
            for f, g in itertools.combinations(range(len(names)), 2):
                rows.append({"corruption": corruption, "severity": severity, "model_f": names[f], "model_g": names[g],
                             "jaccard_flips": jaccard(flipped[f], flipped[g]),
                             "jaccard_flips_if_independent": independent_jaccard(flipped[f].mean(), flipped[g].mean()),
                             "jaccard_errors": jaccard(wrong[f], wrong[g]),
                             "jaccard_errors_if_independent": independent_jaccard(wrong[f].mean(), wrong[g].mean())})
    pd.DataFrame(rows).round(4).to_csv(out_dir / "failure_overlap.csv", index=False)

    # --- metric I: rank agreement (descriptive)
    tau = pd.DataFrame({"corruption": corruptions,
                        "tau_severity_avg": [mt.kendall_tau(A0, Abar[:, c]) for c in range(len(corruptions))],
                        **{f"tau_s{s}": [mt.kendall_tau(A0, Acs[:, c, i]) for c in range(len(corruptions))]
                           for i, s in enumerate(severities)}})
    tau.round(3).to_csv(out_dir / "kendall_tau.csv", index=False)

    # --- ablation 6: classes with the largest drop (A16, descriptive)
    categories = torchvision.models.ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    per_image = pd.DataFrame({"label": subset["label"], "wnid": subset["wnid"],
                              "clean": correct[:, 0, :].mean(axis=0), "corrupted": correct[:, 1:, :].mean(axis=(0, 1))})
    classes = per_image.groupby(["label", "wnid"])[["clean", "corrupted"]].mean().reset_index()
    classes["class_name"] = [categories[i] for i in classes["label"]]
    classes["drop_pts"] = 100 * (classes["clean"] - classes["corrupted"])
    classes[["clean", "corrupted"]] *= 100
    # Rank on the printed (2-decimal) values, ties by class label: equal drops differ in the last float bit across
    # machines, which made nlargest order them differently on Colab and on the laptop (testing.md, "Laptop check").
    (classes.round(2).sort_values(["drop_pts", "label"], ascending=[False, True]).head(10)
     .to_csv(out_dir / "classes_largest_drop.csv", index=False))

    # --- ablation 5 + sanity check 12: official transforms vs matched clean (reference only)
    official_file = prediction_file(pred_dir, "official_transform_clean.csv")
    preprocessing = None
    if official_file.exists():
        official = pd.read_csv(official_file).groupby("model")["correct"].mean()
        preprocessing = pd.DataFrame({
            "model": names, "published_pct": [cfg["models"][n]["published_top1"] for n in names],
            "official_transform_subset_pct": [100 * official[n] for n in names], "matched_clean_pct": 100 * A0})
        preprocessing["official_minus_matched_pts"] = preprocessing["official_transform_subset_pct"] - preprocessing["matched_clean_pct"]
        preprocessing["within_1.5_of_published"] = \
            (preprocessing["official_transform_subset_pct"] - preprocessing["published_pct"]).abs() <= 1.5
        preprocessing.round(2).to_csv(out_dir / "preprocessing_check.csv", index=False)

    # --- sanity checks 11 and 13
    clean_preds = pd.read_csv(prediction_file(pred_dir, "clean_0.csv"))
    rng = np.random.default_rng(0)
    shuffled = {m: float((d["pred_label"].to_numpy() == rng.permutation(d["true_label"].to_numpy())).mean())
                for m, d in clean_preds.groupby("model")}
    non_monotone = [{"model": names[m], "corruption": corruptions[c], "from_severity": severities[s],
                     "acc_increase_pts": round(100 * float(Acs[m, c, s + 1] - Acs[m, c, s]), 3)}
                    for m in range(len(names)) for c in range(len(corruptions)) for s in range(len(severities) - 1)
                    if Acs[m, c, s + 1] > Acs[m, c, s]]                              # A9: reported, never removed

    summary = {
        "n_images": len(subset), "bootstrap_samples": len(counts),
        "H1": {"verdict": h1_verdict, "clean_ties": h1.loc[h1["clean_tie"], ["model_f", "model_g"]].drop_duplicates().values.tolist(),
               "n_tests": int((~h1["clean_tie"]).sum()),
               "significant_reversals": h1.loc[h1["significant_reversal"], ["model_f", "model_g", "corruption"]].values.tolist()},
        "H2": h2,
        "H3": {"verdict": h3_verdict, "top_model": top,
               "significant": h3.loc[h3["other_significantly_smaller_drop"], ["other_model", "corruption"]].values.tolist()},
        "sanity_shuffled_label_accuracy": shuffled,
        "sanity_non_monotone_severity": non_monotone,
        "sanity_official_within_1.5": None if preprocessing is None else dict(zip(names, preprocessing["within_1.5_of_published"].tolist())),
    }
    (path(cfg, "results_dir") / "summary.json").write_text(json.dumps(summary, indent=2))
    return main, summary


def main():
    main_table, summary = run_analysis(load_config())
    print(main_table.to_string(index=False))
    print(json.dumps({k: summary[k]["verdict"] for k in ("H1", "H2", "H3")}, indent=2))


if __name__ == "__main__":
    main()
