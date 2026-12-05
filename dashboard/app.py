"""Results dashboard. It only READS result files written by the pipeline; it never runs a model or recomputes a statistic.

  streamlit run dashboard/app.py          (from the repository root)

Sources: results/ (original study), results/extension/baseline/ (sensitivity + descriptive additions),
results/extension/training/ and experiments/ (training extension).
A sidebar switch can show the SYNTHETIC pipeline pilot instead, under a warning banner: its numbers are meaningless.
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_NAME = {"resnet50": "ResNet-50", "vit_b_16": "ViT-B/16", "swin_t": "Swin-T", "convnext_tiny": "ConvNeXt-T"}
MODEL_COLOUR = {"ResNet-50": "#2a78d6", "ViT-B/16": "#eb6834", "Swin-T": "#1baf7a", "ConvNeXt-T": "#eda100"}
GROUP_COLOUR = {"A_pretrained": "#2a78d6", "B_standard": "#eb6834", "C_corruption_aware": "#1baf7a", "D_augmix": "#eda100"}


def read_csv(p):
    return pd.read_csv(p) if Path(p).exists() else None


def read_json(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def colour_scale(mapping):
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


st.set_page_config(page_title="Corruption robustness: results", layout="wide")
st.title("Beyond clean accuracy: corruption robustness of pretrained vision models")
synthetic = st.sidebar.toggle("Show the SYNTHETIC pipeline pilot for the training sections", value=False,
                              help="Random images and a random ResNet-18: shows the pages work, says nothing about robustness.")
if synthetic:
    TRAIN_RES = ROOT / "experiments/synthetic_pilot/results_extension"
    EXP_DIR = ROOT / "experiments/synthetic_pilot/experiments"
    st.warning("SYNTHETIC PILOT: random images, randomly initialised ResNet-18. These training numbers are MEANINGLESS "
               "and must never be quoted. They only show that the pipeline and this dashboard work end to end.")
else:
    TRAIN_RES, EXP_DIR = ROOT / "results/extension/training", ROOT / "experiments"
BASE_RES = ROOT / "results"
SENS = ROOT / "results/extension/baseline"
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
split = yaml.safe_load((ROOT / "configs/extension/holdout_split.yaml").read_text())
training_done = (TRAIN_RES / "summary.json").exists()

tabs = st.tabs(["Overview", "Model comparison", "Severity", "Training", "Generalisation", "Statistics",
                "Failure analysis", "Reproducibility"])

# ------------------------------------------------------------------ 1. overview
with tabs[0]:
    st.subheader("Research questions and status")
    status = pd.DataFrame([
        ("RQ1", "Do clean rankings of 4 frozen models hold under corruption?", "Executed (original study, Colab T4)"),
        ("RQ1+", "Do the verdicts survive a class-stratified bootstrap?", "Executed (CPU, from saved predictions)"),
        ("RQ2", "Does corruption-aware fine-tuning beat standard fine-tuning on seen corruptions?",
         "Executed" if training_done and not synthetic else "Not yet executed (needs GPU + ImageNet train data)"),
        ("RQ3", "Does it cost clean accuracy?", "Executed" if training_done and not synthetic else "Not yet executed"),
        ("RQ4", "Do gains transfer to a held-out type / held-out families?", "Executed" if training_done and not synthetic else "Not yet executed"),
        ("RQ5", "Does accuracy fall more slowly with severity?", "Executed" if training_done and not synthetic else "Not yet executed"),
        ("RQ6", "Same failures? Calibration?", "Executed" if training_done and not synthetic else "Not yet executed"),
    ], columns=["RQ", "Question", "Status"])
    st.table(status)
    c1, c2, c3 = st.columns(3)
    c1.metric("Evaluation images", "10,000", "10 per class, ImageNet val")
    c2.metric("Conditions", "31", "clean + 6 corruptions x 5 severities")
    c3.metric("Frozen models", "4", "torchvision IMAGENET1K_V1")
    st.markdown(f"**Holdout split (frozen before training):** seen = {', '.join(split['seen'])}; held-out type = "
                f"{', '.join(split['heldout_type'])}; held-out families = {', '.join(split['heldout_family'])}.")
    st.caption("mCE6 is computed over 6 corruptions on a 10,000-image subset and is NOT comparable to published mCE.")

# ------------------------------------------------------------------ 2. model comparison (original study)
with tabs[1]:
    main = read_csv(BASE_RES / "tables/main_results.csv")
    st.subheader("Original study: top-1 accuracy (%) on the matched subset")
    show = main.assign(model=main["model"].map(MODEL_NAME))
    st.dataframe(show, hide_index=True)
    long = show.melt(id_vars="model", value_vars=[c for c in show if c.endswith("_pct")], var_name="condition",
                     value_name="accuracy")
    long["condition"] = long["condition"].str.replace("_pct", "")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("condition:N", sort=None, title=None), xOffset="model:N",
        y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 100]), title="Top-1 accuracy (%)"),
        color=alt.Color("model:N", scale=colour_scale(MODEL_COLOUR)),
        tooltip=["model", "condition", alt.Tooltip("accuracy:Q", format=".2f")]), use_container_width=True)
    ret = read_csv(SENS / "retention_and_intervals.csv")
    if ret is not None:
        st.subheader("Robustness retention = mCA / clean (added analysis)")
        st.dataframe(ret.assign(model=ret["model"].map(MODEL_NAME))[
            ["model", "clean_pct", "mCA_pct", "retention_pct", "retention_lo_image", "retention_hi_image"]], hide_index=True)

# ------------------------------------------------------------------ 3. severity
with tabs[2]:
    acc = read_csv(BASE_RES / "tables/accuracy_by_condition.csv")
    corruption = st.selectbox("Corruption", list(cfg["corruptions"]))
    models = st.multiselect("Models", list(MODEL_NAME), default=list(MODEL_NAME), format_func=MODEL_NAME.get)
    d = acc[acc["model"].isin(models) & acc["corruption"].isin(["clean", corruption])].copy()
    d["model"] = d["model"].map(MODEL_NAME)
    band = alt.Chart(d).mark_area(opacity=0.15).encode(x="severity:O", y="acc_lo:Q", y2="acc_hi:Q",
                                                      color=alt.Color("model:N", scale=colour_scale(MODEL_COLOUR)))
    line = alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("severity:O", title="Severity (0 = matched clean)"),
        y=alt.Y("acc_pct:Q", scale=alt.Scale(domain=[0, 100]), title="Top-1 accuracy (%)"),
        color=alt.Color("model:N", scale=colour_scale(MODEL_COLOUR)),
        tooltip=["model", "severity", alt.Tooltip("acc_pct:Q", format=".2f"), alt.Tooltip("acc_lo:Q", format=".2f"),
                 alt.Tooltip("acc_hi:Q", format=".2f")])
    st.altair_chart(band + line, use_container_width=True)
    st.caption("Shaded: 95% paired-bootstrap interval (original study, B = 2,000).")
    slopes = read_csv(SENS / "severity_slopes.csv")
    if slopes is not None:
        st.subheader("Accuracy change per severity step (least-squares slope, pts)")
        st.dataframe(slopes.pivot(index="model", columns="corruption", values="slope_pts_per_step").rename(index=MODEL_NAME))

# ------------------------------------------------------------------ 4. training
with tabs[3]:
    if not training_done:
        st.info("Training extension not yet executed. The code, tests and Colab notebook are ready "
                "(notebooks/extension_colab.ipynb); it needs ImageNet TRAIN images and a GPU.")
    else:
        rows = []
        for f in sorted(EXP_DIR.glob("*/*/seed_*/metrics.csv")):
            m = pd.read_csv(f)
            m["run"] = f"{f.parents[1].name} {f.parent.name}"
            m["group"] = f.parents[1].name
            rows.append(m)
        if rows:
            m = pd.concat(rows)
            metric = st.radio("Curve", ["train_loss", "dev_loss", "dev_top1", "dev_top5"], horizontal=True)
            st.altair_chart(alt.Chart(m).mark_line(point=True).encode(
                x="epoch:O", y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False)), detail="run:N",
                color=alt.Color("group:N", scale=colour_scale(GROUP_COLOUR)),
                strokeDash="run:N", tooltip=["run", "epoch", metric, "train_s"]), use_container_width=True)
            st.caption("y axis does not start at 0. Dev = held-out ImageNet TRAIN images, never the evaluation subset.")
            st.dataframe(m.groupby("run")[["train_s", "dev_s"]].sum().rename(columns=lambda c: c + " (total)"))

# ------------------------------------------------------------------ 5. generalisation
with tabs[4]:
    mt = read_csv(TRAIN_RES / "main_table.csv")
    if mt is None:
        st.info("Not yet executed.")
    else:
        groups = mt[mt["kind"].str.startswith("group")]
        long = groups.melt(id_vars="name", value_vars=["clean", "seen", "heldout_type", "heldout_family"],
                           var_name="category", value_name="accuracy")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("category:N", sort=["clean", "seen", "heldout_type", "heldout_family"], title=None),
            xOffset="name:N", y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 100]), title="Top-1 (%)"),
            color=alt.Color("name:N", scale=colour_scale(GROUP_COLOUR), title="group"),
            tooltip=["name", "category", alt.Tooltip("accuracy:Q", format=".2f")]), use_container_width=True)
        st.dataframe(mt, hide_index=True)

# ------------------------------------------------------------------ 6. statistics
with tabs[5]:
    st.subheader("Original study: verdicts (image-level paired bootstrap, Holm)")
    st.json({h: read_json(BASE_RES / "summary.json")[h]["verdict"] for h in ("H1", "H2", "H3")})
    sens = read_json(SENS / "summary.json")
    if sens:
        st.subheader("Sensitivity: class-stratified bootstrap")
        st.write(f"All verdicts unchanged: **{sens['all_verdicts_unchanged']}**; median interval width "
                 f"stratified / image = {sens['H1']['median_ci_width_ratio']:.3f}. The original results stand.")
        st.dataframe(read_csv(SENS / "sensitivity_h1_stratified_vs_image.csv"), hide_index=True)
    fam = read_csv(TRAIN_RES / "comparison_families.csv")
    if fam is not None:
        st.subheader("Training extension: pre-declared families (Holm within each family)")
        st.json(read_json(TRAIN_RES / "summary.json"))
        st.dataframe(fam, hide_index=True)
        st.dataframe(read_csv(TRAIN_RES / "seed_variation.csv"), hide_index=True)
        st.caption("Bootstrap intervals = image-sampling uncertainty given the trained seeds. Seed SD = variation "
                   "between training runs. They are different sources of uncertainty and are never combined.")

# ------------------------------------------------------------------ 7. failure analysis
with tabs[6]:
    st.subheader("Original study: failure overlap and agreement")
    st.dataframe(read_csv(SENS / "cross_model_agreement.csv"), hide_index=True)
    st.dataframe(read_csv(SENS / "hardest_classes_all_models.csv"), hide_index=True)
    for name in ("failure_vs_A.csv", "calibration.csv", "class_changes_C_vs_B.csv", "failure_examples.csv"):
        t = read_csv(TRAIN_RES / name)
        if t is not None:
            st.markdown(f"**{name}**")
            st.dataframe(t, hide_index=True)
    img = TRAIN_RES / "graphs/failure_examples_gradcam.png"
    if img.exists():
        st.image(str(img), caption="Grad-CAM shows where the class score is sensitive, not why the model decided.")

# ------------------------------------------------------------------ 8. reproducibility
with tabs[7]:
    st.code(Path(ROOT / "logs/reproduce_log.txt").read_text()[:1500], language="text")
    st.markdown("**Frozen settings:** subset seed 0, original bootstrap seed 1 (B = 2,000), extension bootstrap seed 3.")
    metas = sorted(EXP_DIR.glob("*/*/seed_*/metadata.json"))
    for f in metas:
        with st.expander(str(f.relative_to(ROOT))):
            st.json(json.loads(f.read_text()))
    if not metas:
        st.info("No training run metadata yet.")
