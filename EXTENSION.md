# Extension: from robustness evaluation to robustness improvement

This repository contains the original study ("Do Robustness Rankings Hold?", see `README.md`) **unchanged**, plus an
extension that asks: *can corruption-aware fine-tuning improve a pretrained ResNet-50's robustness, at what clean
cost, and does it transfer to corruption types and families not used in training?*

**Status on 2026-12-05:** all experiments are done. 7 fine-tuning runs (B and C × 3 seeds, D × 1) were trained and
evaluated on the 31 test conditions, and the pre-registered analysis ran as "confirmatory".

**Answer in one paragraph:** corruption-aware fine-tuning (C) beats standard fine-tuning (B) by **+27.6 points** on the
two training corruptions (Gaussian noise, defocus blur) with **no meaningful clean cost** (−0.3 points). The gain
transfers to the held-out motion blur (**+4.0**) but hardly to the held-out families brightness, contrast and JPEG
(**+0.7**, below the 1-point threshold). Standard fine-tuning by itself lowers noise robustness (31.6% → 20.5%). The
exploratory AugMix-style run (D, one seed) is best on both held-out categories. Details: `reports/research_report.md`,
Sections 14–16.

| Top-1 % (test) | Clean | Seen | Held-out type | Held-out families | mCA6 |
|---|---|---|---|---|---|
| A frozen | 74.57 | 35.17 | 38.80 | 53.96 | 45.17 |
| B standard (3 seeds) | 74.87 | 30.94 | 39.37 | 53.36 | 43.55 |
| C corruption-aware (3 seeds) | 74.57 | **58.50** | 43.41 | 54.05 | **53.76** |
| D AugMix-style (1 seed) | 74.13 | 35.72 | **48.70** | **56.15** | 48.10 |

## Start here
| If you want to… | Read / run |
|---|---|
| read the results | `reports/research_report.md` (PDF: `reports/research_report.pdf`) |
| understand the project from first principles | `documentation/LEARNING_GUIDE.md` |
| prepare for questions | `documentation/INTERVIEW_PREPARATION.md` |
| see the design (frozen before any training) | `documentation/extension_methodology.md`, `documentation/generalization_protocol.md` |
| see what was run and decided, day by day | `documentation/extension_experiment_log.md` |
| reproduce | `documentation/extension_reproducibility.md` |
| browse results | `streamlit run dashboard/app.py` |

## Commands (repository root)
```bash
pip install -r requirements-extension.txt          # torch/torchvision as in requirements.txt
python -m pytest -q                                 # 51 passed, 1 skipped (20 original + 32 extension)
bash run_all.sh                                     # original study, unchanged
python -m src.extension.analysis baseline           # sensitivity + descriptive additions (real predictions, CPU, ~20 s)
python -m src.extension.figures baseline
python -m src.extension.analysis training --config configs/extension/full_resnet50.yaml   # from predictions/extension/
python -m src.extension.figures training --config configs/extension/full_resnet50.yaml
python -m src.extension.synthetic_pilot             # pipeline check on synthetic data (~4 min; numbers meaningless)
streamlit run dashboard/app.py
# GPU (Colab): notebooks/extension_colab.ipynb, steps E1-E7; Kaggle fallback: kaggle/ext_colab.py
```

## Feature status
| Feature | Status |
|---|---|
| Original study (predictions, manifest, tables, figures, H1–H3) | **Done and verified** — re-run 2026-11-30, all 13 data files identical |
| Class-stratified bootstrap sensitivity of H1–H3 | **Done** on the real predictions — all verdicts unchanged |
| Retention, severity slopes, cross-model agreement, hardest classes | **Done** on the real predictions (descriptive) |
| Training subset from ImageNet train split + leakage checks | **Done** (Colab, 2026-11-30): 55,000 images, all checks passed |
| Learning-rate pilot | **Done**: LR 0.001 (with a caveat, see the report, Section 8) |
| Evaluator, Group-A agreement check | **Done**: Group A matches the original predictions on 100% of images, all 31 conditions |
| Groups B and C × 3 seeds | **Done** (Colab T4) |
| Group D (AugMix-style) × 1 seed | **Done** (Kaggle T4, with gradient accumulation — a documented deviation) |
| Families P, S1–S4, decisions E1–E5 | **Done**, label "confirmatory" |
| Calibration (ECE, NLL, Brier, top-5), fixed/broken images, class changes | **Done** (descriptive) |
| Grad-CAM failure-example figure | **Done** (examples chosen by a fixed rule) |
| Dashboard | Reads the real result files |
| Synthetic end-to-end pilot | Pipeline check only — numbers meaningless by design |
| More seeds for D, a second architecture | **Not done** (future work) |

## New files (original files changed: `README.md` and `documentation/experiment_log.md`; one file removed from `documentation/`)
```
EXTENSION.md                       this file
.gitignore                         data, weights, checkpoints, secrets, synthetic-pilot output
requirements-extension.txt
configs/extension/                 holdout_split.yaml (frozen), full_resnet50.yaml, pilot_lr_resnet50.yaml, smoke_synthetic.yaml
src/extension/                     config, augment, data, train, evaluate, metrics, stats, analysis, gradcam, figures, synthetic_pilot
tests/test_ext_*.py                32 tests (CPU, synthetic)
notebooks/extension_colab.ipynb    GPU steps E1-E7 with stop-points
kaggle/ext_colab.py, ext_run_on_kaggle.py   fallback used for Group D when Colab's free GPU ran out
dashboard/app.py                   Streamlit, read-only over result files
data/train_subset/                 train_subset.csv: the 55,000 training-split file names (no images)
experiments/resnet50/              one folder per run: config, log, metrics, metadata (checkpoints git-ignored)
experiments/_interrupted_colab/    runs stopped by Colab disconnects or the D out-of-memory crash (kept for the record)
predictions/extension/             per-image predictions, 8 runs x 31 conditions
results/extension/baseline/        new analyses of the original predictions (+ graphs/)
results/extension/training/        training results: tables, summary.json, graphs/
logs/                              the scripts and logs of each Colab step (e1–e7) and the Kaggle upload
reports/research_report.md / .pdf  report; build_pdf.py renders the PDF
documentation/                     EXTENSION_AUDIT, extension_methodology, generalization_protocol, extension_experiment_log,
                                   extension_testing, extension_reproducibility, limitations, LEARNING_GUIDE,
                                   INTERVIEW_PREPARATION
```
Model checkpoints (`final.pt`, ~95 MB each) are not in the repository; they stay on the author's Google Drive.
