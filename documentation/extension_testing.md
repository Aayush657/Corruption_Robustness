# Testing — extension

The original checks 1–17 (`testing.md`) are unchanged; none of the original tests was edited or weakened.
Run everything from the repository root: `python -m pytest -q`. All extension tests are CPU-only and use synthetic
data; none downloads anything (one test uses the ResNet-50 weights only if they are already cached, otherwise it skips).

**Last full run: 2026-12-05, `cr-ext-venv` (Python 3.11.0, torch 2.15.0+cpu): 51 passed, 1 skipped, 222 s**
(20 original + 32 extension tests). On 2026-11-30 the original tests also passed in the original pinned venv `p50-venv`.
**Colab run: 2026-12-01, T4 runtime, project folder on Drive after the X30/X31 fixes: 49 passed, 2 skipped, 149 s.**

| # | Check | Test | Status |
|---|---|---|---|
| X1 | Standard / corruption transforms give (3, 224, 224) finite tensors; unknown augment kind rejected | `test_standard_and_dev_transform_shapes` | Tested and passed |
| X2 | p = 0 never corrupts, p = 1 always does, p = 0.5 ≈ half; output uint8 in range, same size | `test_corruption_probability_and_range` | Tested and passed |
| X3 | AugMix uses exactly the 9 official default ops (no ImageNet-C overlap ops); ops keep 224x224 RGB; 3 views; reproducible from the generator | `test_augmix_ops_and_views` | Tested and passed |
| X4 | Training subset: per-class counts, seeded train/dev split, shorter side 256, stops reading once every class is full, same seed → same split; an image byte-identical to an evaluation image is skipped and replaced by the next one of its class | `test_build_train_subset_split_resize_and_early_stop` | Tested and passed |
| X5 | HF label disagreeing with the WordNet ID, or a missing class, stops the build | `test_build_train_subset_rejects_bad_labels_and_missing_classes` | Tested and passed |
| X6 | **Leakage:** a validation-named file, overlap with the validation list, or a prefix/WordNet mismatch all fail | `test_leakage_checks` | Tested and passed |
| X7 | Byte-identical training/evaluation image is caught | `test_byte_duplicate_check` | Tested and passed |
| X8 | HF train parquet adapter accepts train names (with or without folder), accepts the Hugging Face form `n########_<n>_n########.JPEG` (stored under the canonical name), rejects validation-style names and a class suffix that names another class | `test_hf_train_rows_checks_names` | Tested and passed |
| X9 | A sample depends only on (seed, epoch, index): same output under a different global RNG state, different output next epoch; missing tar member caught | `test_tar_dataset_is_reproducible_per_sample` | Tested and passed |
| X10 | Random-init model: every parameter trainable, 1000 outputs | `test_random_init_model_is_fully_trainable` | Tested and passed |
| X11 | Pretrained ResNet-50 is unfrozen for fine-tuning with the expected weight file, while the ORIGINAL loader still returns a frozen eval-mode model | `test_pretrained_checkpoint_is_unfrozen_but_original_loader_still_frozen` | Tested and passed (weights were cached) |
| X12 | AugMix loss = cross-entropy when the three views agree; larger when they disagree | `test_augmix_loss_reduces_to_cross_entropy_when_views_agree` | Tested and passed |
| X13 | Backprop gives gradients for every parameter; optimiser steps change weights and reduce the loss | `test_backprop_and_optimizer_step_reduce_loss` | Tested and passed |
| X14 | Mixed precision is off on CPU (autocast is a no-op) | `test_cpu_autocast_is_a_no_op` | Tested and passed. **CUDA AMP path not unit-tested (no GPU)**; it ran in the LR pilot and in B/C training on a T4 (E2, E4) |
| X15 | **Checkpoint/resume:** a run killed in epoch 2 and restarted ends with the same weights (≤ 1e-6) as an uninterrupted run; metrics.csv columns; cosine LR decays; metadata complete; finished run not overwritten; changed settings refused | `test_interrupted_training_resumes_to_identical_weights` | Tested and passed |
| X16 | Schema v2 confidence columns equal the full softmax: argmax, max prob, p(true), Brier identity, top-5; FP16 refused on CPU | `test_predict_v2_confidence_columns_are_consistent` | Tested and passed |
| X17 | Schema v2 = v1 columns (same order) + extras; one row per image; the ORIGINAL `check_manifest` verifies the v2 folder; evaluation resumes; Group-A agreement check = 1.0 for identical, catches one changed prediction | `test_evaluation_schema_manifest_resume_and_agreement` | Tested and passed |
| X18 | ECE by hand (0, 0.4, 0.2, edge bins) | `test_ece_by_hand` | Tested and passed |
| X19 | NLL and Brier by hand; NLL clamped | `test_nll_and_brier_by_hand` | Tested and passed |
| X20 | Severity slope, category means, retention by hand; works with extra bootstrap axes | `test_severity_slope_and_categories` | Tested and passed |
| X21 | Agreement, fixed/broken by hand | `test_agreement_fixed_broken` | Tested and passed |
| X22 | Class-stratified counts keep every class size, are reproducible, resample, work with the original `bootstrap_accuracy`, unbiased | `test_stratified_counts_keep_class_sizes` | Tested and passed |
| X23 | Stratified interval collapses when all variation is between classes (known answer) | `test_stratified_interval_narrower_when_classes_differ` | Tested and passed |
| X24 | Holm is applied within the declared family and nowhere else | `test_family_table_applies_holm_within_the_family` | Tested and passed |
| X25 | Seed summary (mean/SD/min/max; SD undefined for one seed); p = 0 reported as < 0.001 | `test_seed_summary_and_p_format` | Tested and passed |
| X26 | Baseline sensitivity: image scheme = original analysis exactly; planted reversals found under both schemes | `test_baseline_sensitivity_reproduces_original_and_keeps_planted_reversals` | Tested and passed |
| X27 | **Planted answer for E1–E5:** C better than B only on seen corruptions (and flatter seen slope) → E1 supported and meaningful (+19 pts), E2 no meaningful clean cost, E3/E4 not supported (exactly 0), E5 supported (+3 pts/step); families have 4/4/4/3 tests; no S3 without D; zero seed SD for identical seeds | `test_training_analysis_finds_planted_effects` | Tested and passed |
| X28 | Grad-CAM map shape, range [0, 1], works on a frozen model, depends on the class explained | `test_grad_cam_shape_range_and_frozen_model` | Tested and passed |
| X29 | **End to end on CPU:** synthetic data → train B and C → checkpoint → reload → 31 conditions → metrics → summary | `test_end_to_end_synthetic_pipeline_on_cpu` | Tested and passed (83 s) |
| X30 | Predicted class on an exact logit tie = the lower class index, as `src/inference.predict` (argmax); top-5 unaffected. Added after the first real Group A run disagreed with the original on 25 tied images | `test_predict_v2_breaks_ties_like_the_original_argmax` | Tested and passed (failed before the fix) |
| X31 | A `git` call that times out (slow Drive mount) is recorded as "unknown" instead of stopping training | `test_slow_git_is_recorded_as_unknown_not_a_crash` | Tested and passed |
| X32 | Gradient accumulation (Group D, added 2026-12-03 after the out-of-memory crash): with no BatchNorm, two halves give the same loss and weights as one batch | `test_gradient_accumulation_gives_the_same_step_as_one_batch` | Tested and passed |

## Other checks run (not unit tests)
- Synthetic pilot with all three trained groups and two seeds (`python -m src.extension.synthetic_pilot`): ran end to end
  in 3 min 49 s. Numbers meaningless by construction.
- Baseline extension analysis on the real predictions: image-level intervals and Holm p-values equal to the committed
  `h1_pairwise_reversals.csv` (checked by script).
- Dashboard: started with `streamlit run dashboard/app.py`; all 8 tabs rendered without errors with real baseline files
  and with the synthetic-pilot toggle (warning banner shown) — checked in the browser.
- Colab notebook: every code cell parses as Python (shell lines excluded). Its commands were run on Colab step by step
  (E1–E7, see `extension_experiment_log.md`); the notebook file itself has not been run top to bottom.
- Figures: rendered and inspected by eye (legend placement, integer epoch ticks, line style per seed fixed after the
  first look).

- Real runs (E1–E7, `extension_experiment_log.md`): Group A through the new evaluator agreed with the original
  predictions on 100.00% of images in all 31 conditions; every run's `final.pt` SHA-256 matched its `metadata.json`
  before evaluation; Kaggle checked all 34 uploaded files against the Drive MD5s; the 374 result files copied to this
  folder match `results/extension/EXT_DRIVE_MD5.txt`.

## Not unit-tested (ran on real data instead)
CUDA mixed precision, `data.py prepare` on the real Hugging Face shards, Group A's ≥ 99.9% agreement and the Grad-CAM
figure on real images were not unit-tested; all ran on real data on Colab (E1–E7 in `extension_experiment_log.md`).
