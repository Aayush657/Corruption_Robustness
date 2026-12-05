# Phase 0 — Repository audit (before any extension work)

Date: 2026-11-30. Audited copy: `main` at commit `adfe158` of https://github.com/Aayush657/Corruption_Robustness
(cloned to `C:\Users\aayus\Projects\Corruption_Robustness`, which is kept untouched as a pristine reference).
All extension work lives in a separate full copy with history,
`C:\Users\aayus\Projects\Corruption_Robustness_Extension`, on the local branch
`extension/corruption-aware-training`. Nothing has been pushed.

## 1. What was read
Every file in the repository: `README.md`, `config.yaml`, `requirements.txt`, `reproduce.py`, `run_all.sh`,
`demo.py`, all of `src/` (common, prepare_dataset, models, inference, metrics, bootstrap, analysis,
visualisation), all four test files, all of `documentation/` (methodology, experiment_log, testing,
reproducibility; `proposal.pdf` was not re-read), `notebooks/colab_run.ipynb`,
`kaggle/*.py`, `data/README.md`, the prediction manifest and file schema, every table in `results/tables/`,
`results/summary.json`, `results/pilot_report.json`, `results/environment.txt` (head), and `logs/reproduce_log.txt`.
The report's LaTeX source is **not** in the GitHub repository; it exists only in the author's local project
folder (`report/main.tex`, `report/references.bib`), whose bibliography was read to reuse verified citations.

## 2. Current architecture (verified against the code, not only the README)

```
prepare_dataset.py  HF parquet -> val_labels.csv -> subset_10k.csv (seed 0, 10/class)
                    Zenodo ImageNet-C (streamed, MD5-checked) -> conditions/<corruption>_<s>.tar (subset files only)
                    original JPEGs -> Resize 256 -> CenterCrop 224 -> JPEG q85 -> conditions/clean_0.tar
models.py           4 frozen torchvision IMAGENET1K_V1 checkpoints; checkpoint file names asserted
inference.py        each condition decoded once; identical uint8 tensor to all models; [0,1] + mean/std; FP16;
                    argmax only -> predictions/<condition>.csv (v1 schema) + MANIFEST.sha256 (resumable)
metrics.py          correct[model, condition, image] -> accuracy, drops, mCA, CE/mCE6, flip rate, Kendall tau
bootstrap.py        paired image-level bootstrap as a (B, N) counts matrix shared by all models/conditions;
                    percentile CI; two-sided bootstrap p; Holm
analysis.py         H1 (36 tests, one Holm family), H2 (sign-change counts, recomputed per sample),
                    H3 (18 tests, Holm), ablation/failure tables, sanity checks -> results/tables, summary.json
visualisation.py    4 figures drawn only from the tables
reproduce.py        manifest check -> analysis -> figures -> main table (the one-command reproduction)
```

Prediction schema v1 (one CSV per condition, all four models stacked):
`image_id, filename, wnid, true_label, model, corruption, severity, pred_label, correct`.
**No confidence or probability is stored**, so calibration metrics (ECE, NLL, Brier) cannot be computed from
the existing predictions. Any calibration result requires re-running a model.

## 3. Existing findings (as committed; reproduced in this audit)
| Model | Clean | mCA | mCE6 (subset, not comparable to published mCE) |
|---|---|---|---|
| ResNet-50 | 74.57 | 45.17 | 72.05 |
| ViT-B/16 | 79.87 | 62.05 | 50.29 |
| Swin-T | 77.07 | 55.84 | 58.91 |
| ConvNeXt-T | 79.00 | 57.83 | 55.62 |

H1 contradicted (3 significant reversals of 36, Holm), H2 supported (N_high − N_low = 2.5, CI [2.0, 3.5]),
H3 contradicted (under contrast, Swin-T and ConvNeXt-T lose a smaller share than ViT-B/16).

## 4. Test and reproduction status (run during this audit)
| Check | Result |
|---|---|
| `python -m pytest -q` (original suite, pinned venv `p50-venv`: Python 3.11.0, torch 2.15.0+cpu) | **19 passed, 1 skipped** (the skipped one is the opt-in 650 MB model smoke test, `P50_SMOKE=1`) |
| `reproduce.main()` with `results_dir` redirected to a scratch folder (so committed results are not overwritten) | "checksums OK for 32 prediction files"; H1 contradicted / H2 supported / H3 contradicted |
| Regenerated tables vs committed tables (line endings ignored) | **All 12 tables and `summary.json` identical** |

What the existing tests protect: metric formulas on hand examples; bootstrap counts = resamples, weighted
accuracy = explicit resample, SE matches theory, pairing; p-value and Holm by hand; planted reversals found
and no false reversals (end-to-end on synthetic predictions); clean-tie exclusion from the Holm family;
manifest tampering is caught; subset is deterministic and balanced; HF label/name checks; matched-clean
geometry; resumable download and MD5 check; extraction keeps only subset files; demo corruptions are bounded
and monotone in severity.

## 5. Discrepancies found (documentation vs repository)
1. README's layout lists `report/` (LaTeX source + PDF). The repository contains only the compiled PDF at the root
   (`UCS532_P50_1024170416_report.pdf`); the LaTeX source is not committed.
2. `methodology.md` names the proposal `P50_Corruption_Robustness_Proposal.pdf`; the repository file is
   `documentation/proposal.pdf`.
3. `config.yaml` groups corruptions into the project's own families (noise, blur, photometric, compression). The
   ImageNet-C paper groups them as noise, blur, weather (brightness) and digital (contrast, JPEG). Both groupings are
   used explicitly in the extension's generalisation protocol so no claim depends on the choice.
4. `requirements.txt` is the laptop environment; the full run used Colab (Python 3.13.16, torch 2.14.1+cu130). Already
   documented in the README; not an error.
None of these affects a reported number. They are recorded here and left unchanged in the original files.

## 6. Missing capabilities (relative to the extension brief)
- No training code at all (models are frozen by design; `models.load_model` sets `requires_grad_(False)`).
- No training dataset: the only ImageNet images used are the 10,000 **validation** images, which must stay evaluation-only.
- No probability outputs (see §2), so no calibration metrics.
- No class-stratified bootstrap (the subset is exactly 10 images per class, so a stratified resample is natural).
- No checkpoint-level evaluation for non-torchvision weights.
- No Grad-CAM / attribution, no dashboard.

## 7. Compute and data constraints (measured on this machine)
- Laptop: Windows 11, Intel i7-13620H, 15.7 GB RAM, Intel UHD graphics only — **no CUDA GPU**. 30 GB free on C:.
- Documented CPU speed (experiment_log, 2026-11-24): ResNet-50 FP32 inference 8.5 images/s. Training costs roughly
  3x inference, so even a 1-epoch CPU fine-tune on 50,000 images would take days. **Real training must run on a GPU
  (Colab T4), as the original full run did.**
- The ImageNet-C condition tars (31 x 10,000 images) are on the author's Google Drive, not on this laptop. **No
  evaluation on real corrupted images is possible locally.**
- ImageNet **training** images: not on this machine. The Hugging Face `ILSVRC/imagenet-1k` dataset (already used for
  the validation split) also contains the training split; it is gated and needs the author's own token.
- The four torchvision weight files are already cached locally (`~/.cache/torch/hub/checkpoints`), so the real
  ResNet-50 can be used for CPU pipeline tests without any download.

## 8. Risks
| Risk | Mitigation |
|---|---|
| Data leakage: fine-tuning on the evaluation images | Train only on ImageNet **train**-split images; assert no training file name appears in `val_labels.csv`/`subset_10k.csv`; dev split also taken from the train split |
| "Seen" corruptions at train time are re-implementations, not the official ImageNet-C files | Use ImageNet-C's published severity parameters; document every deviation; evaluate only on the official files |
| Claiming generalisation to unseen *families* when only a sibling type was held out | Holdout split frozen in `generalization_protocol.md` with both "unseen type, seen family" and "unseen family" categories |
| Tuning on the final evaluation set | Hyperparameters chosen only on a dev split carved from ImageNet train; the 31 conditions are evaluated once per final checkpoint |
| Over-reading single-seed results | 3 seeds planned for B and C; seed variation reported separately from bootstrap (image) variation |
| Colab session limits | Per-epoch checkpoints with exact resume; one prediction file per condition, skipped when done (same pattern as the original) |
| Changing the original study | Original files are not modified; extension code lives in `src/extension/`, outputs in `predictions/extension/` and `results/extension/` |

## 9. Proposed plan (executed in later phases)
1. Freeze the extension design (`extension_methodology.md`, `generalization_protocol.md`) before any extension result.
2. Small, readable training and evaluation code in `src/extension/`, re-using the original modules wherever possible
   (`read_condition`, `load_correctness`, `bootstrap_accuracy`, `holm`, `percentile_ci`, `demo.CORRUPTIONS`).
3. CPU tests on synthetic data, then an end-to-end synthetic pilot.
4. New analyses that **can** run now on the existing predictions (class-stratified bootstrap sensitivity, severity
   slopes, robustness retention, cross-model agreement, class-level difficulty), clearly labelled as additions.
5. Colab notebook for the GPU parts (training-subset preparation, LR pilot, training, evaluation).
6. Dashboard, report, learning guide, interview guide; final verification.
