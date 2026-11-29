# Do Robustness Rankings Hold? Comparing Four Pretrained Vision Backbones Under Common Image Corruptions

*A paired, inference-only study on a fixed ImageNet-C subset.*
Aayush Sharma (Roll No. 1024170416) · UCS532 Computer Vision · Sessional Open Challenge, problem P50, Track A.

## Problem
Image classifiers are usually ranked by accuracy on clean images. We test whether that ranking still holds when
the same images are corrupted. Four frozen torchvision ImageNet-1K checkpoints are evaluated on the same 10,000
ImageNet validation images under 31 conditions (matched clean + 6 ImageNet-C corruptions x 5 severities). A paired
bootstrap with Holm correction tests whether any clean accuracy ordering between two models reverses under a
corruption. Hypotheses and decision rules were fixed before any result was seen (`documentation/methodology.md`).

| Model | torchvision weights | Checkpoint file |
|---|---|---|
| ResNet-50 | `ResNet50_Weights.IMAGENET1K_V1` | resnet50-0676ba61.pth |
| ViT-B/16 | `ViT_B_16_Weights.IMAGENET1K_V1` | vit_b_16-c867db91.pth |
| Swin-T | `Swin_T_Weights.IMAGENET1K_V1` | swin_t-704ceda3.pth |
| ConvNeXt-T | `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | convnext_tiny-983f1562.pth |

Corruptions: Gaussian noise, defocus blur, motion blur, brightness, contrast, JPEG compression.
The study compares these checkpoints, not architecture families in general.

## Dataset and subset used
- **Clean images and labels:** ImageNet-1K validation set (50,000 images), gated Hugging Face copy
  https://huggingface.co/datasets/ILSVRC/imagenet-1k at the commit pinned in `config.yaml`. You need your own
  account that has accepted the ImageNet terms.
- **Corrupted images:** official ImageNet-C JPEGs, https://zenodo.org/records/2235448 (CC-BY-4.0); archives
  `noise.tar`, `blur.tar`, `weather.tar`, `digital.tar`, each checked against its published MD5.
- **Subset:** 10 images per class = 10,000 images, drawn with `seed 0` from the sorted file list of each class,
  fixed before any evaluation. The list is committed: `data/subset/subset_10k.csv`.
- No images, archives or model weights are in this repository (`data/README.md` explains how to get them).

## Reproduce the main table (one command)
```bash
pip install -r requirements.txt
bash run_all.sh
```
`run_all.sh` needs no GPU, no images and no weights. It checks the 32 committed prediction files against
`predictions/MANIFEST.sha256` (the repo stores them gzip-compressed as `*.csv.gz` to stay small; the check is on
the decompressed bytes, which are exactly the CSVs written by `src/inference.py`), recomputes every table (`results/tables/`, `results/summary.json`) and figure
(`results/graphs/`), prints the main table and the seeds, and writes the log `logs/reproduce_log.txt`.
It takes about 5 s on a laptop CPU.

## Seeds
Subset `seed = 0`; bootstrap `seed = 1` (B = 2,000 samples); both in `config.yaml` and printed at the top of
`logs/reproduce_log.txt`. Inference is deterministic (frozen weights, evaluation mode, no augmentation).

## Hardware and runtime
| Step | Hardware | Runtime |
|---|---|---|
| Data preparation (`src/prepare_dataset.py`) | Google Colab (CPU runtime) | ImageNet-C streaming dominated by the ~50 GB download (`noise.tar` alone: 1 h 25 min) |
| Pilot, FP16 check (1,000 images) | Colab, NVIDIA Tesla T4 | minutes |
| Full inference, 4 models x 31 conditions x 10,000 images (1.24 M predictions) | Colab, NVIDIA Tesla T4, FP16, batch 128 | about 57 min |
| Analysis + figures (`bash run_all.sh`) | Laptop CPU (Intel i7-13620H) | about 5 s |

Software of the full run (`results/environment.txt`): Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130.
`requirements.txt` holds the versions used on the laptop for tests and `run_all.sh`.

## Results
Top-1 accuracy (%) on the 10,000-image subset; clean = matched clean; 95% bootstrap intervals in brackets;
per-corruption values are averaged over the 5 severities. mCE6 uses our 6 corruptions on a subset and is **not**
comparable to published mCE. Source: `results/tables/main_results.csv`.

| Model | Clean | Gauss. noise | Defocus | Motion | Brightness | Contrast | JPEG | mCA | mCE6 |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 74.57 [73.68, 75.39] | 31.63 | 38.72 | 38.80 | 68.64 | 39.11 | 54.12 | 45.17 [44.56, 45.75] | 72.05 |
| ViT-B/16 | 79.87 [79.10, 80.65] | 60.80 | 52.11 | 57.10 | 77.05 | 59.37 | 65.89 | 62.05 [61.39, 62.72] | 50.29 |
| Swin-T | 77.07 [76.25, 77.86] | 51.94 | 44.32 | 50.21 | 73.45 | 60.21 | 54.92 | 55.84 [55.15, 56.52] | 58.91 |
| ConvNeXt-T | 79.00 [78.23, 79.77] | 47.45 | 46.95 | 51.38 | 75.59 | 62.17 | 63.44 | 57.83 [57.18, 58.49] | 55.62 |

Hypotheses (rules fixed before the results; `results/summary.json`):
- **H1 (primary), clean orderings hold under every corruption: contradicted.** 3 significant reversals out of 36
  tests (Holm): under contrast Swin-T and ConvNeXt-T overtake ViT-B/16; under Gaussian noise Swin-T overtakes
  ConvNeXt-T.
- **H2, ordering changes are more frequent at high severity: supported.** Sign changes 2.0 (severities 1–2) vs
  4.5 (severities 4–5); difference 2.5, 95% interval [2.0, 3.5].
- **H3, the clean-best model loses the smallest share everywhere: contradicted.** Under contrast ViT-B/16 loses
  25.7% of its clean accuracy, Swin-T 21.9% and ConvNeXt-T 21.3% (both differences significant).

Sanity checks passed: shuffled labels give 0.09–0.14% accuracy; accuracy falls at every severity step; each
model's official transform on the subset is within 1.5 points of its published accuracy.

## Repository layout
```
config.yaml             the single configuration file (subset, conditions, models, seeds, settings)
run_all.sh              ONE COMMAND: reproduce all tables, figures and the main table
reproduce.py            what run_all.sh runs: checksums -> tables -> figures -> main table
src/common.py           config loading, the 31 conditions
src/prepare_dataset.py  subset selection, ImageNet-C extraction, matched clean images, checks
src/models.py           loads the four frozen models
src/inference.py        pilot, full run, official-transform reference -> predictions/
src/metrics.py          accuracy, drops, CE, flip rate, Kendall's tau
src/bootstrap.py        paired bootstrap, p-values, Holm correction
src/analysis.py         H1-H3 with the pre-registered rules + ablation / failure-analysis tables
src/visualisation.py    figures drawn from the result tables
predictions/            per-image predictions for every model and condition + SHA-256 manifest
results/                tables, figures, summary, pilot report, environment
logs/                   reproduce_log.txt (seeds, checksums, main table)
notebooks/colab_run.ipynb  the full pipeline on Google Colab, step by step
kaggle/                 fallback GPU route (prepared, not needed for the final run)
data/                   how to obtain the data; data/subset/ holds the fixed file lists
documentation/          methodology (frozen decisions), experiment log, testing, AI-assistance log
report/                 the CVPR-format report (LaTeX source and PDF)
demo.py                 live demo on any photo (NOT part of the results)
tests/                  unit and end-to-end tests (python -m pytest -q)
```

## Full pipeline (needs the data and a GPU)
On Google Colab, `notebooks/colab_run.ipynb` runs these in order (T4 GPU, data on Google Drive):
`python -m src.prepare_dataset labels --src <hf_parquet_dir>` → `subset` → `imagenet_c` →
`clean_source --src <hf_parquet_dir>` → `matched_clean` → `validate`, then `python -m src.inference pilot` →
`run` → `official`, then `bash run_all.sh`.

## Live demo (not part of the experiment)
`python demo.py photo.jpg --severity 3` shows the four models' top-1 guesses on any photo, clean and under the six
corruptions, and saves `demo_output.png`. It runs offline on a CPU. Its corruptions are simple re-implementations
for the demo; every reported number comes from the official ImageNet-C files via `run_all.sh`.

## Credits
- ImageNet: O. Russakovsky et al., IJCV 2015; Hugging Face copy `ILSVRC/imagenet-1k` (ImageNet terms of access).
- ImageNet-C: D. Hendrycks and T. Dietterich, ICLR 2019; data https://zenodo.org/records/2235448 (CC-BY-4.0).
  Matched-clean preprocessing follows `make_imagenet_c.py` in https://github.com/hendrycks/robustness (Apache-2.0).
- AlexNet reference errors for CE: `imagenet.py` in https://github.com/google-research/augmix (Apache-2.0).
- Pretrained weights and model code: torchvision, https://github.com/pytorch/vision (BSD-3-Clause):
  ResNet-50 (He et al., 2016), ViT-B/16 (Dosovitskiy et al., 2021), Swin-T (Liu et al., 2021),
  ConvNeXt-T (Liu et al., 2022).
- Report template: CVPR author kit, https://github.com/cvpr-org/author-kit.

## AI declaration
AI assistants (Claude, Anthropic, used through Claude Code) were used for: the code in `src/`, `tests/`,
`reproduce.py`, `run_all.sh`, `demo.py` and the Colab notebook; the configuration file; the repository
documentation; and drafting and copy-editing the report and slides. All AI-generated code was reviewed and tested,
and is understood by the author. The research questions, hypotheses, decision rules and study design (the project
proposal) and the decisions recorded as the author's in `documentation/experiment_log.md` contain no AI-generated
content. Details: `documentation/ai_assistance_log.md`.
