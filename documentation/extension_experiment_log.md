# Extension experiment log

Entries in order. Every run, setting, outcome and decision of the extension. The original study's log
(`experiment_log.md`) is not edited apart from two lines removed on 2026-12-05. Decisions that are Aayush's to make are listed as **pending**, never assumed.

## 2026-11-30 — Setup and audit
- Instructions from Aayush: work in a separate folder, read the whole repository first, do not change the existing
  repository, do not push, keep the project at the level of a third-year CSE student, work autonomously overnight.
- Cloned `Aayush657/Corruption_Robustness` (`main`, commit `adfe158`) to `C:\Users\aayus\Projects\Corruption_Robustness`.
  That clone is kept **pristine** (verified: `git status` clean). All work is in a second full copy with history,
  `C:\Users\aayus\Projects\Corruption_Robustness_Extension`, local branch `extension/corruption-aware-training`,
  `origin` pointing at GitHub. **Nothing pushed.** (A first branch made in the pristine clone was deleted unused
  when Aayush asked for nothing to be added there.)
- Environments: original tests in the existing `C:/Users/aayus/p50-venv` (pinned versions); extension work in a new
  venv `C:/Users/aayus/cr-ext-venv` (Python 3.11.0, torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy 2.4.6,
  pandas 3.1.1, streamlit 1.67.0), outside both project folders.
- Original suite: **19 passed, 1 skipped** (the opt-in weight-download smoke test).
- Original reproduction, written to a scratch folder so committed results were not overwritten: "checksums OK for 32
  prediction files", H1 contradicted / H2 supported / H3 contradicted; **all 12 tables and `summary.json` identical to
  the committed ones** (line endings ignored).
- Mistake during this step, recorded for honesty: the first reproduction attempt passed a POSIX-style path to Windows
  Python, which wrote its output to `C:\c\Users\...\scratchpad\repro`. The output files were deleted; empty folders
  `C:\c\Users\aayus\AppData\Local\Temp\...` remain (a safety check stopped a broader delete) — Aayush can remove `C:\c`.
- Sources verified on the web (2026-11-30): official AugMix `augmentations.py` and `imagenet.py` (ops, magnitudes,
  defaults width 3 / depth 1–3 / severity 1 / α 1, JSD weight 12, clamp 1e-7, CE on clean logits only); official
  `make_imagenet_c.py` severity parameters for the six corruptions (match `demo.py`; defocus also has an alias blur,
  motion blur uses Wand/ImageMagick with a random angle in [−45°, 45°]).
- Audit written: `EXTENSION_AUDIT.md`.

## 2026-11-30 — Design frozen before any extension result
- `extension_methodology.md` and `generalization_protocol.md` written and frozen, `configs/extension/holdout_split.yaml`
  created: seen = Gaussian noise, defocus blur; held-out type = motion blur; held-out families = brightness, contrast,
  JPEG. Families P, S1–S4 and decision rules E1–E5 fixed, including the 1-point practical-effect threshold and the
  1-point clean non-inferiority margin.
- The design is not changed after results. Aayush approved going ahead with it before the first training run
  (Colab session 1 below).

## 2026-11-30 — Code and tests
- `src/extension/`: config, augment, data, train, evaluate, metrics, stats, analysis, gradcam, figures,
  synthetic_pilot. Original files are imported, never edited.
- Extension tests: 29 new tests in 4 files (all synthetic, CPU, no download except an optional test that uses the
  already-cached ResNet-50 weights). See `extension_testing.md`.
- Bugs found by running the code (all before any real result): figure code picked A's per-run row instead of its
  group row (A's run id equals its group name); training-curve figure globbed the wrong depth; retention divided by
  zero when clean accuracy was 0 (random network in the synthetic pilot); a read-only NumPy array warning in the
  evaluator. All fixed, tests re-run.

## 2026-11-30 — Synthetic end-to-end pilot — **pipeline check only, numbers meaningless**
- `python -m src.extension.synthetic_pilot`: 4 fake classes, 6 training images per class (4 train + 2 dev) built with
  the real `build_train_subset`; 20 fake evaluation images x 31 fake conditions; random-init ResNet-18; groups B, C, D x
  seeds 0, 1; 2 epochs x 2 steps; evaluation of A, B, C, D; full analysis. Ran in 3 min 49 s on the laptop CPU.
- Every stage produced the files the next stage reads. The resulting "verdicts" are artefacts of random data and
  are **not results**.

## 2026-11-30 — Baseline sensitivity and descriptive additions — **real result, original predictions**
Declared in `extension_methodology.md` §8 before running. The original image-level results remain the reported ones.
- Image-level re-run inside the new code reproduces the committed H1 table exactly (intervals and Holm p-values).
- **Class-stratified bootstrap (B = 2,000, seed 3): all verdicts unchanged.** H1 contradicted with the same three
  reversals (ViT-B/16 vs Swin-T under contrast, ViT-B/16 vs ConvNeXt-T under contrast, ConvNeXt-T vs Swin-T under
  Gaussian noise; Holm p 0.002, < 0.001, < 0.001 in both schemes). H2: N_high − N_low = 2.5, interval [2.0, 3.5] in
  both. H3 contradicted with the same two cases.
- Stratified intervals are narrower: median width ratio 0.917 over the 36 H1 differences (range 0.844–0.987).
- Robustness retention (mCA / clean, image-bootstrap 95% CI): ResNet-50 60.57% [60.01, 61.15], ViT-B/16 77.69%
  [77.14, 78.21], Swin-T 72.45% [71.89, 73.05], ConvNeXt-T 73.20% [72.66, 73.76].
- Severity slopes (pts per severity step; every interval narrower than 0.6 pts): ResNet-50 is the most
  severity-sensitive model on 5 of 6 corruptions (all except defocus blur, where ConvNeXt-T −11.89 and Swin-T −11.50
  are steeper than ResNet-50 −10.70). Steepest single slope: ResNet-50 under contrast, −15.72.
- Cross-model prediction agreement drops from 79–85% on clean images to 49–64% under corruption (mean over the 30
  corrupted conditions); the three newer models agree with each other more (63–64%) than with ResNet-50 (49–52%).

## 2026-11-30 — CPU training throughput — compute check, synthetic input
- Real ResNet-50 (`IMAGENET1K_V1`, cached weights), full fine-tuning step (forward + backward + SGD), FP32, batch 16,
  random 224x224 input, 10 threads, laptop i7-13620H: **3.0 images/s**. One 50,000-image epoch would take 4.6 h; the
  planned B and C runs (2 groups x 3 seeds x 6 epochs) about 7 days. Confirms that real training must run on a GPU.

## 2026-11-30 — Full test suite
- `python -m pytest -q` in `cr-ext-venv`: **48 passed, 1 skipped** in 181 s (19 original tests unchanged + 29 extension
  tests; the skipped one is the original opt-in weight-download smoke test).

## 2026-11-30 — Colab session 1: setup and step E1 (Aayush approved going ahead)
- Runtime: Colab free tier, **Tesla T4** (15 GB), driver 580.82.07. Project copied to Drive as a zip of the local folder
  (synthetic-pilot output and caches excluded); `P50_data/` (conditions + `clean_source.tar`) already on Drive.
- Full test suite on Colab: 46 passed, 2 skipped, **1 failed**: `test_interrupted_training_resumes_to_identical_weights`.
  Cause: on Colab the test trained on the GPU, where cuDNN + FP16 are not bit-deterministic (two runs gave different
  final weights, sha256 `2bda…` vs `9982…`). It is a CPU-determinism test, so it now passes `device=torch.device("cpu")`
  explicitly. No code change; passes on CPU locally and on Colab.
- Probe of the first train shard (`data/train-00000-of-00294.parquet`, 294 shards in total): 4,358 rows covering 987
  classes in shuffled order, so the 55-images-per-class subset needs only a small fraction of the shards.
- E1 first attempt stopped on the name check, as designed: Hugging Face names train images
  `n03954731_53652_n03954731.JPEG` (class id repeated). `hf_train_rows` now accepts that form only when the suffix
  equals the image's own class and stores the canonical ImageNet name (`n03954731_53652.JPEG`); test extended with the
  Hugging Face form and a wrong-class suffix. Nothing had been written before the stop.
- E1 restarted after the changed tests passed on Colab (16 passed, 1 skipped).
- E1 second attempt built the 55,000-image subset, then the byte-duplicate leakage check **failed hard: 4 training
  images were byte-identical to images in the 10,000-image evaluation subset** (ImageNet has a few exact train/val
  copies). The subset was not used for anything; `train_subset.tar` and `train_subset.csv` were deleted (log kept on Drive
  as `logs/e1_prepare_attempt2_duplicates.log`).
- Rule added before any training or result (methodology §4 amendment): during the build, an image whose SHA-256 equals
  that of any evaluation image is skipped and the next image of the same class in shard order is taken, so every class
  still has 55 images; the hard post-build check is unchanged. Test added. E1 started a third time.
- Note on the wait loop: a `pgrep -f` wait matched its own command line and never ended; interrupted (the build had
  already exited) and replaced by waiting on the saved process ID.
- **E1 done (third attempt, ~9 min):** 25 of 294 train shards read (`train-00000` … `train-00024`). Skipped as
  byte-identical to evaluation images: `n02087394_2007`, `n02114367_1739`, `n02791270_20435`, `n03146219_25016`.
  Result: 55,000 training-split images (50,000 train + 5,000 dev, 55 per class); all leakage checks passed, including
  "no training image is byte-identical to an evaluation image". `P50_data/train_subset.tar` 1,536,399,360 bytes;
  `data/train_subset/train_subset.csv` 55,000 rows (on Drive; to be copied back with the results).

## 2026-11-30 — Step E2: learning-rate pilot (Colab T4) — **pilot, dev split only**
- Group B, seed 0, 2 epochs, batch 128, AMP; training tar copied to the runtime's local disk (Drive-mounted reads not
  used for training). GPU at 100% utilisation, 6.7 GB; **~285 s per training epoch + ~19 s dev pass** (≈ 170 img/s).

| LR | dev top-1 after epoch 1 | dev top-1 after epoch 2 | dev loss (ep. 2) | final.pt sha256 |
|---|---|---|---|---|
| 0.001 | 85.92% | **85.80%** | 0.491 | `0670571a4ea1219e…` |
| 0.003 | 83.60% | 84.42% | 0.544 | `2fecd27ff0f012a5…` |
| 0.01 | 71.46% | 78.94% | 0.775 | `0cc46b74403789dc…` |

- **Pre-declared rule** (highest dev top-1 after 2 epochs; ties → smaller LR): **LR = 0.001**, written into
  `configs/extension/full_resnet50.yaml`. The 10,000 evaluation images were not touched.
- **Caveat found while running (not anticipated in the design):** the dev images come from the ImageNet *train* split,
  which the pretrained `IMAGENET1K_V1` weights were trained on, so dev accuracy (≈ 86%, vs ≈ 76% on validation images)
  partly measures how much of the original fit a run keeps. This biases the pilot towards the smallest LR. The ranking
  is monotonic with large gaps (1.4 and 5.5 points). Raised with Aayush before any full run.
- Measured cost for planning: a 6-epoch B or C run ≈ 31 min on a T4; evaluation of 31 conditions not yet timed.

## 2026-11-30 — Step E3: Group A through the new evaluator (Colab T4)
- Aayush chose to keep LR 0.001 after reading the E2 caveat. The Drive copy of `full_resnet50.yaml` was updated to match
  the local file (sha256 of the LF text `cad0826d…`; the first check failed only because the Drive copy still had a
  second "Status" comment line, which was removed). Colab runtime: torch 2.14.1+cu130, cuDNN 92800, Tesla T4, the same
  torch build and GPU as the original study (`results/environment.txt`). The 31 condition tars were copied to the
  runtime's local disk before evaluation.
- **Attempt 1 failed the pre-declared check (rule: every condition ≥ 99.9% agreement).** Agreement min 99.75%
  (defocus blur 5), mean 99.89%; 10 of 31 conditions below 99.9%. Accuracies matched the original within ±0.02 points.
  The script stopped before any training, as designed.
- Diagnosis on defocus blur 5, same runtime and images: the ORIGINAL `src/inference.predict` run again reproduced the
  committed v1 predictions **exactly (100%)**, so the hardware/software was not the cause; the new `predict_v2` differed
  on 25 images, and **all 25 were exact ties between the two highest FP16 logits** (46 tied images in that condition).
  Cause: `predict_v2` took the class from `topk(5)[0]` of the softmax on the CPU, which does not break ties like
  `argmax` (lower class index wins). Fix: `pred_label = p.argmax(dim=1)`, the same rule as the original code; top-5
  unchanged. New test X30 fails before the fix and passes after. The rejected predictions were moved to
  `logs/e3_attempt1_topk_ties/` on Drive (not used for anything).
- Second bug found while re-running the tests on Colab: `git status` on the Drive-mounted project exceeded the 10 s
  timeout and `subprocess.TimeoutExpired` (not an `OSError`) crashed `train.environment()`. Fix: timeout 60 s, and a
  failed/slow git call is recorded as `"unknown"` (git_dirty too) instead of stopping training. New test X31.
  Extension tests on Colab after both fixes: 19 passed (`test_ext_train_eval.py`, `test_ext_augment_data.py`).
- **Attempt 2: Group A agreement with the original predictions = 100.00% in all 31 conditions** (min 1.0, mean 1.0).
  Clean accuracy 74.57%, identical to the original. ~20 s per condition (JPEG decoding is the bottleneck, GPU mostly idle).

## 2026-11-30 — Step E4: Groups B and C, seed 0 (Colab T4) — **interrupted by the Colab GPU limit**
- Run straight after E3 by `logs/e34.sh` (stops on the first error). LR 0.001, 6 epochs, batch 128, AMP.
- **B_standard seed 0: finished.** Dev top-1 per epoch 85.46 / 85.16 / 85.12 / 85.60 / 85.40 / 85.30
  (final checkpoint = epoch 6; no early stopping or best-epoch selection, as declared); ~285 s per epoch + ~19 s dev. Evaluated on all 31
  conditions (`predictions/extension/B_standard_s0/`, ~20 s per condition), 17:06–17:48 UTC.
- **C_corruption_aware seed 0: interrupted.** Started 17:48 UTC; epoch 1 dev top-1 83.70%, 418 s per epoch + 20 s dev
  (slower than B: the corruptions are computed on Colab's 2 CPU cores, GPU 40–70% busy). Some time after 17:58 UTC Colab
  disconnected the runtime ("usage limits"; a new GPU runtime was refused). The last finished epoch's checkpoint is on
  Drive; `src.extension.train` resumes from it with the same command (tested: X15).
- No B-vs-C comparison exists yet; nothing about the hypotheses has been looked at.

## 2026-12-01 — Step E4 resumed (new Colab T4 runtime)
- C stopped after epoch 1 (only `last.pt` from epoch 1 on Drive; metadata status "running"). New T4 runtime at
  19:45 UTC; test suite on Drive first: 49 passed, 2 skipped. `logs/e34.sh` restarted unchanged, appending to
  `logs/e34.log` after a marker line: it re-copies the data to the runtime, skips A and B (finished), resumes C from
  epoch 1, then evaluates C.
- Note: epochs 2–6 of C run on a different runtime from epoch 1. Resume restores weights, optimiser, scaler, LR schedule
  and sample order (X15), but GPU training is not bit-deterministic, so C is not bit-identical to an uninterrupted run.
- **C_corruption_aware seed 0: finished** 20:35 UTC. Dev top-1 per epoch 83.70 / 84.92 / 85.28 / 85.32 / 85.24 / 85.50;
  epochs 2–6 took 479–501 s each + ~22 s dev (epoch 1: 418 s). Evaluated on all 31 conditions
  (`predictions/extension/C_corruption_aware_s0/`), done 20:46 UTC; `logs/e34.log` ends with ALL_DONE. **Step E4 done.**
- Next steps queued in `logs/e567.sh` (log `logs/e567.log`), started automatically after E4: E5 (seeds 1, 2 for B and C),
  E7 analysis on A/B/C, E6 (D seed 0), E7 again with D, Grad-CAM. Same order as the notebook except that the analysis
  also runs once before D, so a result exists if the free GPU runs out during D (it only rewrites derived files).

## 2026-12-01/02 — Step E5 started (Colab T4) — **interrupted by the Colab GPU limit again**
- **B_standard seed 1: finished** 21:21 UTC. Dev top-1 per epoch 84.36 / 84.98 / 85.22 / 85.62 / 85.44 / 85.54; 312–343 s
  per epoch + ~20 s dev. Evaluated on all 31 conditions (`predictions/extension/B_standard_s1/`), 21:22–21:33 UTC.
- **C_corruption_aware seed 1: started 21:33 UTC, no epoch finished** (no checkpoint on Drive). The runtime ended some
  time after 21:33 (the browser tab had been closed and Colab's GPU usage limit was reached). Restarting `logs/e567.sh`
  skips everything finished and starts C seed 1 from epoch 1.
- 2026-12-02 09:00 UTC: a GPU runtime was still refused ("usage limits"); status read from a CPU-only runtime.
- 2026-12-02 10:50 UTC: a T4 was granted again. `logs/e567.sh` restarted (appending to `logs/e567.log` after a marker
  line; the stale `logs/e34.pid` renamed to `e34.pid.finished` so the script does not wait on a reused process ID).
  B seed 1 skipped as finished; C seed 1 training started from epoch 1 at 10:58 UTC.
- C seed 1: dev top-1 84.60 / 84.46 / 84.32 after epochs 1–3 (406–415 s per epoch), last seen 11:23 UTC. The runtime
  was then disconnected again (GPU "usage limits", after ~35 min of GPU time) and a new GPU was refused at ~11:50 UTC.
  The last finished epoch's checkpoint is on Drive; C seed 1 resumes from it.

## 2026-12-02 — C seed 1 finished; first (exploratory) analysis (Colab)
- Correction to the entry above: the browser lost its connection at ~11:25 UTC but the runtime kept running. **C seed 1
  finished**: dev top-1 84.60 / 84.46 / 84.32 / 85.06 / 84.90 / 85.34 (406–415 s per epoch); evaluated on all 31
  conditions, done 11:51 UTC. B seed 2 started 11:51 UTC and the GPU was taken away before its epoch 1 finished (no
  checkpoint). GPU still refused at 17:00 UTC.
- **E7 run early on a CPU-only runtime** (17:09 UTC, `results/extension/training/` on Drive, figures in `graphs/`), on
  A + B seeds 0–1 + C seeds 0–1. The code labels it **"exploratory (fewer than 3 seeds)"**; it is overwritten when all
  runs exist. Group means, top-1 % (seed SD in brackets):

  | | clean | seen (noise, defocus) | held-out type (motion blur) | held-out families (bright., contrast, JPEG) | mCA-6 |
  |---|---|---|---|---|---|
  | A pretrained (1 run) | 74.57 | 35.17 | 38.80 | 53.96 | 45.17 |
  | B standard (2 seeds) | 74.86 (0.35) | 31.01 (0.44) | 39.41 (0.22) | 53.28 (0.46) | 43.55 (0.34) |
  | C corruption-aware (2 seeds) | 74.60 (0.24) | 58.49 (0.03) | 43.42 (0.43) | 54.01 (0.14) | 53.74 (0.13) |

  C − B (family P, image bootstrap 95% CI, Holm): seen **+27.48** [27.02, 27.92]; clean −0.26 [−0.67, 0.16], p_holm 0.243
  → "no meaningful clean cost" (margin 1 pt); held-out type **+4.01** [3.70, 4.33]; held-out families +0.73 [0.53, 0.92]
  (p_holm < 0.001 but below the +1.0 pt practical threshold); seen severity slope +6.37 pts/step (family S4).
  Pre-declared verdicts: E1 supported and meaningful, E2 no meaningful clean cost, E3 supported and meaningful, E4
  supported but not practically meaningful, E5 supported. The class-stratified bootstrap gives the same family-P result.
- Read with care: the intervals cover image sampling only, not training-run variation. With 2 seeds the seed SD is
  ~0.1–0.5 pts, small next to the seen and held-out-type effects but comparable to the held-out-family effect (+0.73).
- Side observations (descriptive, not hypotheses): standard fine-tuning (B) is **worse than A on the seen corruptions**
  (−4.17 pts; Gaussian noise 31.6 → 20.6) and its ECE on them rises from 8.2% (A) to 17.9–19.3%, while C's falls to 3.3–3.5%.
  On contrast, C (39.5) is slightly below B (42.0).

## 2026-12-03 — Still no GPU; CPU ruled out; Kaggle fallback prepared; Drive clean-up
- Colab refused a GPU at every retry from ~12:00 UTC on 12-02 (hourly, then every 30 min at Aayush's request).
- **CPU measured, not used.** One ResNet-50 training step on the free Colab CPU runtime (2 vCPU, 12 GB RAM, FP32,
  random data): batch 32 → 23.5 s, peak 3.4 GB; batch 128 (the frozen setting) → 105 s, peak 11.7 GB. That is ~11 h
  per epoch, ~68 h per B/C run, and D (AugMix, 3 views per image) would not fit in memory. A smaller batch would change
  the method, so the remaining runs stay on a GPU.
- **Kaggle fallback written (not run yet):** `kaggle/ext_colab.py` (upload a private dataset with the data, code and
  MD5 list; push the run; fetch the finished runs back into the Drive folders without overwriting a run that finished
  on Colab) and `kaggle/ext_run_on_kaggle.py` (MD5 check, then the same train/evaluate commands as `logs/e567.sh` for
  B s2, C s2, D s0). Both copied to Drive (MD5 equal to the local files). Only compiled so far.
- **Drive clean-up (Aayush approved):** deleted `last.pt` of the four finished main runs (resume-only; `final.pt` kept),
  both checkpoints of the three LR-pilot runs (the pilot's numbers stay in this log and in its log/metadata files) and
  the old `Corruption_Robustness_Extension_colab.zip`; ~1.7 GB, now in Drive's Trash.

## 2026-12-03 — T4 granted again; step E5 resumed (Colab T4)
- 11:17 UTC: a T4 was granted (06:03 UTC: Colab connected a CPU-only runtime although the notebook asks for a T4; it
  was released unused). `logs/e567.sh` restarted unchanged at 11:19 UTC; B s1 and C s1 skipped as finished.
- **B_standard seed 2: finished** ~12:00 UTC, trained from epoch 1 (the 12-02 attempt left no checkpoint). Dev top-1 per
  epoch 85.00 / 84.98 / 85.78 / 85.72 / 85.84 / 85.88; 272–293 s per epoch + ~19 s dev. Evaluated on all 31 conditions
  (`predictions/extension/B_standard_s2/`), done 12:06 UTC; clean top-1 74.91%.
- **C_corruption_aware seed 2: finished.** Dev top-1 per epoch 84.86 / 84.82 / 85.08 / 85.10 / 85.52 / 85.52;
  398–426 s per epoch + ~19 s dev. Evaluated on all 31 conditions, done 12:59 UTC; clean top-1 74.50%. **Step E5 done:**
  B and C now have 3 seeds each. `logs/e567.sh` then ran the analysis, which labels the result "confirmatory".
- **D_augmix seed 0 crashed at its first step: CUDA out of memory** (13:02 UTC). The frozen design (§batch size) puts
  128 images × 3 AugMix views = 384 images through the network at once; that needs more than the T4's 14.6 GB.
  **Deviation (2026-12-03; accepted by Aayush on 2026-12-05):** `train_one_epoch` gains gradient accumulation and D uses
  `accum_steps: 2` — each batch of 128 images goes through the model as two parts of 64 images (192 views each),
  their gradients are added, then one optimiser step and one scheduler step, as before. The loss, the optimiser
  batch (128), the LR schedule and the number of steps are unchanged. What does change: BatchNorm computes its batch
  statistics over 192 views instead of 384, and its running averages are updated twice per step. B and C are
  unaffected (their config, hash and code path are the same: `accum_steps` defaults to 1). New unit test: with no
  BatchNorm, 2 parts give the same loss and weights as one batch (`test_gradient_accumulation_gives_the_same_step_as_one_batch`;
  training/evaluation tests locally: 11 passed). D's crashed run folder (no checkpoint) is kept in
  `experiments/_interrupted_colab/D_augmix_seed_0_oom_accum1/`. D restarted with `logs/e6.sh` (D train + evaluate,
  then the final analysis, figures and Grad-CAM), log in `logs/e6.log`.
- D started 13:10 UTC (9.6 GB of GPU memory with 2 parts). It was **CPU-bound**: at 13:33 the two data-loading
  workers were busy (AugMix is computed on Colab's 2 CPU cores) and the GPU idle, and epoch 1 had not finished after
  23 min. The T4 runtime ended at ~13:35 UTC (~2 h 20 min of GPU time today) and a new GPU was refused. **D has no
  checkpoint.** As agreed with Aayush, D moves to Kaggle (`kaggle/ext_*.py` now run D seed 0 only, same code and
  config); the final analysis follows once D's predictions are back on Drive.

## 2026-12-03 — Step E6 (D seed 0) on Kaggle
- Colab still refused a T4 at ~14:00 UTC. A Colab CPU runtime uploaded the data and code as the **private** Kaggle
  dataset `p50-ext-data` (`kaggle/ext_colab.py upload`, 18:29–18:37 UTC); on Kaggle all 34 files matched the
  Google Drive MD5s.
- Kernel version 1: no GPU (`nvidia-smi: not found`) — the account was not phone-verified yet. Aayush verified it.
- Version 2: 2 × Tesla T4 (torch 2.11.0+cu130, Python 3.13), but training failed at import: the code bundle lacked
  `demo.py` (`src/extension/augment.py` imports its corruption functions). Fix: `demo.py` added to the bundle
  (`CODE` in `kaggle/ext_colab.py`; checked locally that train and evaluate import from the bundle alone) and a
  `reupload` command that makes a new dataset version (19:06–19:13 UTC). `demo.py` is byte-identical on Drive and here.
- Version 3 started 19:14 UTC and was still running at 19:25 (training under way). Nothing trained in versions 1–2.
- **D seed 0 finished** (training 19:15:46–20:40:18 UTC, 6 epochs, ~14 min each, 4995 s; 1 × T4 used of the 2;
  python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130 — newer than on Colab, recorded in `metadata.json`
  and `experiments/kaggle_environment.txt`). Dev top-1 per epoch: 83.34 / 83.46 / 84.26 / 84.16 / 84.10 / 84.32
  (final dev top-5 96.60). All 31 conditions evaluated; kernel log ends `ALL_DONE`. Config hash `a5fcf1e52735`.
- 2026-12-05 09:23 UTC: `ext_colab.py fetch` copied D into `experiments/resnet50/D_augmix/seed_0/` and
  `predictions/extension/D_augmix_s0/` on Drive (the unfinished Colab attempt moved to
  `experiments/_interrupted_colab/D_augmix_seed_0/`). `final.pt` SHA-256 on Drive = the one in `metadata.json`
  (37572e19…). **E6 done.** The final E7 (`logs/e7.sh`: analysis, figures, Grad-CAM) started on a Colab CPU runtime,
  log in `logs/e7.log`.

## 2026-12-05 — Step E7: final analysis, figures, Grad-CAM (Colab CPU)
- `logs/e7.sh` ran 09:23:52–09:26:37 UTC, ended `ALL_DONE`. All files in `results/extension/training/` and its
  `graphs/` (4 figures, incl. `failure_examples_gradcam.png`) regenerated. Label **"confirmatory"**; seeds A 1, B 3,
  C 3, D 1.
- Group means (top-1 %, test): clean A 74.57 / B 74.87 / C 74.57 / D 74.13; seen A 35.17 / B 30.94 / C 58.50 /
  D 35.72; held-out type (motion blur) A 38.80 / B 39.37 / C 43.41 / D 48.70; held-out family A 53.96 / B 53.36 /
  C 54.05 / D 56.15; mCA-6 A 45.17 / B 43.55 / C 53.76 / D 48.10.
- Main family P (C − B, Holm): E1 seen +27.56 pts [27.12, 28.00] supported; E2 clean −0.31 [−0.67, 0.06], no
  meaningful cost (margin 1 pt); E3 held-out type +4.05 [3.76, 4.35] supported; E4 held-out family +0.69
  [0.50, 0.88] supported but below the practical threshold; E5 seen slope +6.43 [6.19, 6.66] supported.
- Family S3 (D, one seed — image-bootstrap CIs only, no seed variation): D − B clean −0.74, seen +4.79, held-out type
  +9.34, held-out family +2.79; D − C clean −0.44 (n.s.), seen −22.78, held-out type +5.29, held-out family +2.10.
  D has the D accumulation deviation above.

- 09:32 UTC, with Aayush's permission: `results/extension/`, `predictions/extension/` (8 runs), `experiments/resnet50/`,
  `experiments/_interrupted_colab/`, `experiments/kaggle_environment.txt` and `logs/` copied from Drive to this
  folder as one tar (374 files, no checkpoints / `.pt`). MD5 list written on Drive:
  `results/extension/EXT_DRIVE_MD5.txt`; all 374 local files match it. The 10 files already here were byte-identical.
  Checkpoints (`final.pt`) stay on Drive only (git-ignored).

## 2026-12-05 — Write-up and tidy-up
- `data/train_subset/train_subset.csv` copied from Drive (with Aayush's permission); SHA-256 `b0837a33…`, the value in
  all 7 runs' `metadata.json`.
- Final numbers written into `reports/research_report.md` (abstract, Sections 4, 6, 8, 10, 14–19; PDF rebuilt),
  `EXTENSION.md`, the README's extension section, `limitations.md`, `extension_reproducibility.md`,
  `extension_testing.md`, `extension_methodology.md` (new Section 12, "What changed during execution"),
  `LEARNING_GUIDE.md`, `INTERVIEW_PREPARATION.md`.
- Dashboard checked headless with Streamlit's `AppTest`: 8 tabs, no exceptions, training tabs show the real results.
- `logs/e3_attempt1_topk_ties/` (6.5 MB of rejected predictions) git-ignored, kept locally.

- Aayush accepted the Group D `accum_steps: 2` deviation (2026-12-03 section).

## Pending
- Nothing.
