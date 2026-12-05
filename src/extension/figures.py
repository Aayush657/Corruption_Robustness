"""Extension figures, drawn only from the tables written by src/extension/analysis.py. From the repository root:

  python -m src.extension.figures baseline                                              -> results/extension/baseline/graphs/
  python -m src.extension.figures training --config configs/extension/full_resnet50.yaml  -> <results_dir>/graphs/

Same style as the original figures (src/visualisation.py). Group colours = the first four slots of a categorical
palette checked for colour-blind separation; every series also has its own marker/hatch and a legend.
Bars start at 0; accuracy axes span 0-100% unless the caption says otherwise.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import ROOT
from src.visualisation import CORRUPTION_LABEL, INK, MODEL_STYLE, MUTED  # also applies the original rcParams

GROUP_STYLE = {  # fixed per group, never by rank. A is the same network as "resnet50" in the original figures.
    "A_pretrained": ("A frozen", "#2a78d6", "o", ""),
    "B_standard": ("B standard FT", "#eb6834", "s", "//"),
    "C_corruption_aware": ("C corruption-aware FT", "#1baf7a", "^", ".."),
    "D_augmix": ("D AugMix FT", "#eda100", "D", "xx"),
}
CATEGORY_LABEL = {"clean": "Clean", "seen": "Seen\n(noise, defocus)", "heldout_type": "Held-out type\n(motion blur)",
                  "heldout_family": "Held-out families\n(bright., contrast, JPEG)"}


def _save(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- baseline additions (original predictions)
def interval_widths(h1, out):
    """Class-stratified vs image-level 95% interval width for the 36 H1 differences (sensitivity analysis)."""
    w_img = 100 * (h1["ci_hi_image"] - h1["ci_lo_image"])
    w_str = 100 * (h1["ci_hi_strat"] - h1["ci_lo_strat"])
    fig, ax = plt.subplots(figsize=(4.2, 4))
    top = max(w_img.max(), w_str.max()) * 1.08
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1, label="equal width")
    ax.scatter(w_img, w_str, s=36, color=MODEL_STYLE["resnet50"][1], edgecolor="white", linewidth=1,
               label="one pair x corruption")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Image-level bootstrap width (pts)",
           ylabel="Class-stratified bootstrap width (pts)")
    ax.set_title(f"H1 intervals: stratified / image width, median {np.median(w_str / w_img):.2f}", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, out)


def retention_bars(table, out):
    """Share of clean accuracy kept under corruption (mCA / clean), image-level 95% interval."""
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, row in enumerate(table.itertuples()):
        label, colour, _ = MODEL_STYLE[row.model]
        ax.bar(i, row.retention_pct, color=colour, width=0.6, edgecolor="white", linewidth=2)
        ax.errorbar(i, row.retention_pct, yerr=[[row.retention_pct - row.retention_lo_image],
                                                [row.retention_hi_image - row.retention_pct]], color=INK, capsize=3)
        ax.annotate(f"{row.retention_pct:.1f}%", (i, row.retention_hi_image), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(table)), [MODEL_STYLE[m][0] for m in table["model"]])
    ax.set(ylim=(0, 100), ylabel="Robustness retention (%)\n= mCA / clean accuracy")
    ax.grid(axis="x", visible=False)
    ax.set_title("Share of clean accuracy kept under the six corruptions", color=INK, fontsize=9)
    _save(fig, out)


def slope_bars(slopes, out):
    """Accuracy change per severity step (least-squares slope over severities 1-5), per corruption and model."""
    corruptions = list(CORRUPTION_LABEL)
    models = list(MODEL_STYLE)
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, m in enumerate(models):
        d = slopes[slopes["model"] == m].set_index("corruption").loc[corruptions]
        label, colour, _ = MODEL_STYLE[m]
        ax.bar(np.arange(len(corruptions)) + (i - 1.5) * width, d["slope_pts_per_step"], width=width, color=colour,
               edgecolor="white", linewidth=1.5, hatch=["", "//", "..", "xx"][i], label=label)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(range(len(corruptions)), [CORRUPTION_LABEL[c] for c in corruptions])
    ax.set_ylabel("Accuracy change per severity step (pts)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Severity sensitivity (closer to 0 = less sensitive)", color=INK, fontsize=9, pad=22)
    _save(fig, out)


def baseline_figures(folder):
    out = folder / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    interval_widths(pd.read_csv(folder / "sensitivity_h1_stratified_vs_image.csv"), out / "interval_width_stratified_vs_image.png")
    retention_bars(pd.read_csv(folder / "retention_and_intervals.csv"), out / "retention_by_model.png")
    slope_bars(pd.read_csv(folder / "severity_slopes.csv"), out / "severity_slopes.png")
    return out


# ---------------------------------------------------------------- training extension
def category_bars(main, out):
    """Clean / seen / held-out type / held-out families accuracy per group (seed means, 95% image-bootstrap CI)."""
    groups = [g for g in GROUP_STYLE if g in set(main["name"])]
    cats = list(CATEGORY_LABEL)
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, g in enumerate(groups):
        r = main[(main["name"] == g) & main["kind"].str.startswith("group")].iloc[0]  # A's run id equals its group
        label, colour, _, hatch = GROUP_STYLE[g]
        xs = np.arange(len(cats)) + (i - (len(groups) - 1) / 2) * width
        vals = [r[c] for c in cats]
        err = [[r[c] - r[f"{c}_lo"] for c in cats], [r[f"{c}_hi"] - r[c] for c in cats]]
        ax.bar(xs, vals, width=width, color=colour, edgecolor="white", linewidth=1.5, hatch=hatch,
               label=f"{label}, seeds = {r['kind'].split('(')[1].split()[0]}")
        ax.errorbar(xs, vals, yerr=err, fmt="none", color=INK, capsize=2, linewidth=1)
    ax.set_xticks(range(len(cats)), [CATEGORY_LABEL[c] for c in cats])
    ax.set(ylim=(0, 100), ylabel="Top-1 accuracy (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=len(groups), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("ResNet-50 by training group (error bars: image-bootstrap 95% CI, given the seeds)", color=INK,
                 fontsize=9, pad=24)
    _save(fig, out)


def contrast_forest(fam, out, alpha=0.05):
    """Every pre-declared contrast with its 95% interval; filled marker = significant after Holm within its family."""
    fam = fam.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(fam) + 1))
    for y, r in fam.iterrows():
        colour = INK if r["significant"] else MUTED
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=colour, linewidth=2)
        ax.plot(r["estimate"], y, "o", color=colour, markerfacecolor=colour if r["significant"] else "white", markersize=6)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(fam)), [f"{r.family}  {r.contrast.replace('_corruption_aware', '').replace('_standard', '').replace('_pretrained', '').replace('_augmix', '')}"
                                    for r in fam.itertuples()], fontsize=7)
    ax.set_xlabel("Difference (pts; slopes: pts per severity step)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Pre-declared contrasts (filled = Holm-significant within its family)", color=INK, fontsize=9)
    _save(fig, out)


def training_curves(experiments_dir, out):
    """Train loss and dev top-1 per epoch for every run (two panels: never two y-scales on one axis)."""
    files = sorted(experiments_dir.glob("*/seed_*/metrics.csv"))  # <arch>/<group>/seed_<s>/
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    for f in files:
        group, seed = f.parents[1].name, f.parent.name.replace("seed_", "s")
        if group not in GROUP_STYLE:
            continue
        label, colour, marker, _ = GROUP_STYLE[group]
        m = pd.read_csv(f)
        style = ["-", "--", ":"][int(seed[1:]) % 3]  # seeds share the group colour, differ in line style
        a1.plot(m["epoch"], m["train_loss"], style, color=colour, marker=marker, markersize=5, linewidth=2,
                label=f"{label} {seed}")
        a2.plot(m["epoch"], 100 * m["dev_top1"], style, color=colour, marker=marker, markersize=5, linewidth=2)
        for ax in (a1, a2):
            ax.set_xticks(m["epoch"])
    a1.set(xlabel="Epoch", ylabel="Training loss")
    a2.set(xlabel="Epoch", ylabel="Dev top-1 (%) [axis not from 0]")
    a1.legend(frameon=False, fontsize=7)
    fig.suptitle("Training curves (dev = held-out ImageNet TRAIN images; never the evaluation subset)", color=INK, fontsize=9)
    _save(fig, out)


def training_figures(results_dir, experiments_dir):
    out = results_dir / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    category_bars(pd.read_csv(results_dir / "main_table.csv"), out / "categories_by_group.png")
    contrast_forest(pd.read_csv(results_dir / "comparison_families.csv"), out / "contrasts_forest.png")
    training_curves(experiments_dir, out / "training_curves.png")
    return out


def main():
    from src.extension.config import load_ext_config
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["baseline", "training"])
    parser.add_argument("--config", default="configs/extension/full_resnet50.yaml")
    args = parser.parse_args()
    if args.part == "baseline":
        out = baseline_figures(ROOT / "results/extension/baseline")
    else:
        _, ext = load_ext_config(args.config)
        out = training_figures(ROOT / ext["out"]["results_dir"], ROOT / ext["out"]["experiments_dir"] / ext["model"]["arch"])
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
