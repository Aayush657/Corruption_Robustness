"""Figures for the report, drawn only from the tables written by src/analysis.py. From the repository root:

  python -m src.visualisation     -> results/graphs/*.png

Colours: one fixed colour per model (checked for colour-blind separation). Every model also has its
own marker shape and a legend, so the figures still work in greyscale print.
"""
import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import pandas as pd

from src.common import load_config, path

MODEL_STYLE = {  # fixed per model, never by rank
    "resnet50": ("ResNet-50", "#2a78d6", "o"),
    "vit_b_16": ("ViT-B/16", "#eb6834", "s"),
    "swin_t": ("Swin-T", "#1baf7a", "^"),
    "convnext_tiny": ("ConvNeXt-T", "#eda100", "D"),
}
CORRUPTION_LABEL = {"gaussian_noise": "Gaussian noise", "defocus_blur": "Defocus blur", "motion_blur": "Motion blur",
                    "brightness": "Brightness", "contrast": "Contrast", "jpeg_compression": "JPEG compression"}
INK, MUTED, GRID, REVERSAL = "#222222", "#6b6b6b", "#e6e6e6", "#d03b3b"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def severity_curves(table, out):
    """Ablation 1: top-1 accuracy against severity (0 = matched clean), with 95% bootstrap intervals."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    clean = table[table["severity"] == 0]
    for ax, corruption in zip(axes.flat, CORRUPTION_LABEL):
        for model, (label, colour, marker) in MODEL_STYLE.items():
            d = pd.concat([clean[clean["model"] == model],
                           table[(table["model"] == model) & (table["corruption"] == corruption)]])
            ax.fill_between(d["severity"], d["acc_lo"], d["acc_hi"], color=colour, alpha=0.15, linewidth=0)
            ax.plot(d["severity"], d["acc_pct"], color=colour, marker=marker, markersize=5, linewidth=2, label=label)
        ax.set_title(CORRUPTION_LABEL[corruption], color=INK)
        ax.set_xticks(range(6), ["clean", "1", "2", "3", "4", "5"])
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Top-1 accuracy (%)")
    for ax in axes[1]:
        ax.set_xlabel("Severity")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Accuracy under increasing corruption severity (shaded: 95% bootstrap interval)", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)  # below the plots, clear of the title
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def pairwise_differences(h1, out):
    """H1: for each pair, the clean difference and the severity-averaged difference per corruption.
    A point left of 0 means the ordering reversed; significant reversals are marked and labelled."""
    pairs = h1[["model_f", "model_g"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    rows = ["Clean"] + list(CORRUPTION_LABEL.values())
    for ax, (f, g) in zip(axes.flat, pairs):
        d = h1[(h1["model_f"] == f) & (h1["model_g"] == g)]
        first = d.iloc[0]
        ys = range(len(rows))
        x = [first["delta0"]] + list(d["delta_c"])
        lo = [first["delta0_lo"]] + list(d["delta_c_lo"])
        hi = [first["delta0_hi"]] + list(d["delta_c_hi"])
        sig = [False] + list(d["significant_reversal"])
        for y, xi, l, h, s in zip(ys, x, lo, hi, sig):
            colour = REVERSAL if s else INK
            ax.plot([100 * l, 100 * h], [y, y], color=colour, linewidth=2)
            ax.plot(100 * xi, y, marker="D" if s else "o", color=colour, markersize=6)
            if s:
                ax.annotate("reversal", (100 * h, y), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        ax.axvline(0, color=MUTED, linewidth=1)
        tie = " (clean tie)" if first["clean_tie"] else ""
        ax.set_title(f"{MODEL_STYLE[f][0]} minus {MODEL_STYLE[g][0]}{tie}", fontsize=9, color=INK)
        ax.set_yticks(list(ys), rows)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("Accuracy difference (percentage points)")
    fig.suptitle("H1: clean vs severity-averaged corrupted accuracy difference per pair (95% bootstrap interval)",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def relative_drop_by_family(family, out):
    """Ablation 2: mean share of clean accuracy lost, per corruption family."""
    families = list(dict.fromkeys(family["family"]))
    width = 0.2
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for i, (model, (label, colour, _)) in enumerate(MODEL_STYLE.items()):
        d = family[family["model"] == model].set_index("family").loc[families]
        xs = [k + (i - 1.5) * width for k in range(len(families))]
        ax.bar(xs, d["rel_drop_pct"], width=width, color=colour, edgecolor="white", linewidth=2,
               hatch=["", "//", "..", "xx"][i], label=label)  # white edge = gap between bars; hatch = shape cue
    ax.set_xticks(range(len(families)), [f.capitalize() for f in families])
    ax.set_ylabel("Mean relative drop (% of clean accuracy)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.set_title("Share of clean accuracy lost, by corruption family", color=INK, pad=24)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def sign_changes_by_severity(h2, out):
    """H2: how many pair-corruption orderings differ from clean at each severity."""
    fig, ax = plt.subplots(figsize=(5, 3.2))
    yerr = [h2["sign_changes"] - h2["ci_lo"], h2["ci_hi"] - h2["sign_changes"]]
    ax.errorbar(h2["severity"], h2["sign_changes"], yerr=yerr, color=INK, marker="o", markersize=6,
                linewidth=2, capsize=3)
    ax.set_xticks(h2["severity"])
    ax.set_xlabel("Severity")
    ax.set_ylabel(f"Orderings differing from clean (of {h2['of_combinations'].iloc[0]})")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.set_title("H2: ordering changes by severity (95% bootstrap interval)", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figures(cfg):
    tables = path(cfg, "results_dir") / "tables"
    out = path(cfg, "results_dir") / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    severity_curves(pd.read_csv(tables / "accuracy_by_condition.csv"), out / "severity_curves.png")
    pairwise_differences(pd.read_csv(tables / "h1_pairwise_reversals.csv"), out / "h1_pairwise_differences.png")
    relative_drop_by_family(pd.read_csv(tables / "family_summary.csv"), out / "relative_drop_by_family.png")
    sign_changes_by_severity(pd.read_csv(tables / "h2_sign_changes_by_severity.csv"), out / "h2_sign_changes_by_severity.png")
    print(f"figures -> {out}")


if __name__ == "__main__":
    make_figures(load_config())
