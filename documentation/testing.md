# Testing and validation

Every check and its actual outcome. Reusable checks live in `tests/`
(run `python -m pytest -q` from the repository root; add `P50_SMOKE=1` for the model smoke test).

| # | Check | Where | Status | Evidence |
|---|---|---|---|---|
| 1 | All four models load; weight files match D1 Table 2 | `test_inference_smoke_cpu`, `models.load_models` | Tested and passed (CPU, torchvision 0.29.2) | 2026-11-16, 1 passed in 230 s incl. 650 MB download |
| 2 | Output dimension is 1,000 | `test_inference_smoke_cpu` | Tested and passed | same run |
| 3 | Subset has exactly 10,000 images | `test_subset_is_fixed_and_balanced` (synthetic labels); `validate` (real) | Tested and passed (synthetic; real data, `validate` 2026-11-24) | 2026-11-16, pytest |
| 4 | Every class has exactly 10 images | same as 3 | Tested and passed (synthetic; real data, `validate` 2026-11-24) | 2026-11-16, pytest |
| 5 | 31 conditions, each with exactly the 10,000 subset files | `prepare_dataset validate`; extraction asserts per archive | Tested and passed (real data, 2026-11-24: all 31 `ok`) | `test_extraction_keeps_only_subset_files` |
| 6 | 4 x 31 x 10,000 = 1,240,000 prediction records | `metrics.load_correctness` asserts | Tested and passed (real predictions, `reproduce.py` 2026-11-25) | smoke test |
| 7 | No duplicate or missing (model, condition, image) | `metrics.load_correctness` asserts | Tested and passed (real predictions, 2026-11-25) | smoke test |
| 8 | Accuracy and drops correct on a hand example | `test_accuracy_and_drops_hand_example` | Tested and passed | 2026-11-16 |
| 9 | Bootstrap correct on synthetic data with a known answer | `test_bootstrap_standard_error_matches_theory`, `test_paired_difference`, `test_weighted_accuracy_equals_explicit_resample` | Tested and passed | SE 0.00433 reproduced within 0.0005 |
| 10 | Holm correct on a hand-worked example | `test_holm_hand_example` | Tested and passed | first run failed because the hand calculation in the test was wrong ([0.5, 0.9] -> [1, 1], not [1, 0.9]); test corrected, code unchanged |
| 11 | Shuffled labels give ~0.1% | `test_shuffled_labels_give_chance_accuracy`; repeat on real predictions | Tested and passed (synthetic; real 2026-11-25) | real predictions: ConvNeXt-T 0.14%, ResNet-50 0.14%, Swin-T 0.09%, ViT-B/16 0.09% |
| 12 | Official-transform clean accuracy within ~1.5 points of published | `inference official` | Tested and passed (2026-11-25) | subset vs published: ResNet-50 76.53 vs 76.13, ViT-B/16 81.04 vs 81.07, Swin-T 81.69 vs 81.47, ConvNeXt-T 82.49 vs 82.52 |
| 13 | Accuracy generally decreases with severity; exceptions reported | `analysis.py` (`sanity_non_monotone_severity` in summary.json) | Tested and passed on synthetic data (a planted jump is reported); real data 2026-11-25 | no non-monotone severity step in any model/corruption (`sanity_non_monotone_severity` = []) |
| 14 | ImageNet-C folder WordNet ID = ground-truth label for every subset file | extraction + `validate` (member names are `<wnid>/<file>` from ImageNet-C and must equal the subset set) | Tested and passed (real data, 2026-11-24) | |
| 15 | Matched clean = 224x224 JPEG made like ImageNet-C | `test_matched_clean_is_224_jpeg_with_imagenet_c_geometry`; `validate` | Tested and passed (synthetic image; real: all 10,000 matched-clean images 224x224, 2026-11-24) | |
| 16 | Prediction checksums match the manifest | `reproduce.check_manifest` | Tested and passed (synthetic; real 2026-11-25: "checksums OK for 32 prediction files") | `test_reproduce_one_command` |
| 17 | One-command reproduction works on a fresh checkout | `python reproduce.py` | Tested and passed on synthetic predictions; real predictions on Colab and on the laptop 2026-11-25 | laptop (Windows, CPU): checksums OK for 32 files, same main table and verdicts; after the tie-break, all 13 data files identical to Colab's; see "Laptop check" below |

Additional checks:
- Resumable download: a connection that closes early is resumed with an HTTP Range request and the
  MD5 still matches (`test_download_resumes_after_early_close`) — Tested and passed.
- Wrong MD5 stops the extraction (`test_extraction_keeps_only_subset_files`) — Tested and passed.
- Resume of inference: a second `run_all` skips finished conditions (`test_inference_smoke_cpu`) — Tested and passed.
- Full suite on 2026-11-16: 14 passed (13 by default + the smoke test with `P50_SMOKE=1`).
- Hypothesis tests on synthetic predictions with a planted answer (`tests/test_analysis.py`, 2,000 images):
  - planted reversals (ResNet-50 best under Gaussian noise; ahead at defocus severities 4–5): H1 finds
    all three planted Gaussian-noise reversals and no reversal between the other models; H2 counts
    3, 3, 3, 6, 6 -> supported; H3 contradicted with ResNet-50 / Gaussian noise — Tested and passed;
  - no reversals plus an exact clean tie (ViT-B/16 = Swin-T): tie detected and excluded from the
    Holm family (30 tests), H1 supported, H2 inconclusive, H3 supported — Tested and passed.
  - First run: one failure in the test itself (it expected 12 tables; 11 is correct because
    `preprocessing_check.csv` needs official-transform predictions). Test corrected, code unchanged.
- Figures rendered from the planted study and inspected by eye: the legend overlapped the title in
  `severity_curves.png`; moved below the plots and re-checked.
- Full suite after these additions: 16 passed, 1 skipped (smoke test, passed separately above).
- Hugging Face route on synthetic parquet files shaped like `ILSVRC/imagenet-1k` (2 files, 50,000 rows):
  labels -> subset -> clean source end to end, right image bytes under the right `<wnid>/<filename>`
  (`test_hugging_face_labels_subset_and_clean_source`); a label that disagrees with the WordNet ID in the
  name, and a name without WordNet ID, both stop the run (`test_hugging_face_label_mismatch_and_bad_name_stop`)
  — Tested and passed (synthetic). First run: 2 failures, both in the tests themselves (a missing
  `parents=True` in the test helper; an off-by-one slice for the expected WordNet ID). Tests corrected, code unchanged.
  Real HF file names: not yet seen (need Aayush's token); checked when the `labels` step runs.
- `matched_clean` before `imagenet_c`: crashed because `conditions/` did not exist (found by reading the code while
  writing the notebook). Fixed; not covered by a separate test.
- `notebooks/colab_run.ipynb`: every code cell parses as Python (shell `!` lines excluded) — Implemented but not tested on Colab.
- Full suite on 2026-11-16 after the Hugging Face adapter: 18 passed, 1 skipped (smoke test).

**First real run on Colab (2026-11-16, CPU runtime: no free T4 was available)**
- Setup: same suite on Colab (Python 3.13): 18 passed, 1 skipped.
- Step 1: 14 validation parquet files, 6.69 GB, downloaded with Aayush's token (pinned commit).
- Step 2 (real data): all 50,000 HF names have the form `ILSVRC2012_val_XXXXXXXX_<wnid>.JPEG`, and the WordNet ID
  in every name agrees with HF's integer label in sorted WordNet-ID order. 50,000 labels, 1,000 classes;
  subset 10,000 images, 1,000 classes (checks 3–4 on real data) — Tested and passed.
- Step 3 (real data): all 10,000 subset originals found and packed; 10,000 matched-clean images made — Tested and passed
  (224x224 check runs in `validate`, step 5).
- Step 4, first attempt: **failed** at once with `tarfile.ReadError: invalid header`. Cause: the Zenodo `.tar` files
  are gzip-compressed (first bytes `1f 8b`, checked for all four archives), but the code opened them as plain tar
  (`mode="r|"`). The extraction test used a plain tar, so it missed this. Fix: `mode="r|*"` (detects compression).
  The test now builds a gzip archive like the real ones and its fake download computes the MD5 only over the bytes
  actually read; it failed before the fix ("truncated header") and passes after. Full suite: 18 passed, 1 skipped.
  The one-line fix was applied to the Drive copy from a temporary Colab cell (deleted afterwards).
- Step 4, second attempt: streaming correctly (blur.tar, about 5 MB/s from Zenodo).
  blur.tar: MD5 verified, 100,000 files kept (38 min); digital.tar: MD5 verified, 100,000 files kept (35 min).

**Second Colab session (2026-11-19, T4 runtime)**
- The first runtime stopped while no browser tab was attached (the in-app browser pane had closed). The last output
  on screen was weather.tar at 960,470 archive members, without the "MD5 verified" line. On restart, step 4 skipped
  weather.tar as finished. This is safe: a condition file only gets its final `.tar` name after the archive MD5
  matches and its file set equals the 10,000 subset files (`extract_imagenet_c`), so the archive had finished after
  the screen stopped updating. Step 5 (`validate`) checks all 31 conditions again.
- Drive mount failed twice in the in-app browser ("credential propagation was unsuccessful"); it worked in Chrome
  with the Google account that owns the notebook. No code change.
- Setup on the T4: 18 passed, 1 skipped. The four weight files downloaded under the expected names
  (`resnet50-0676ba61`, `vit_b_16-c867db91`, `swin_t-704ceda3`, `convnext_tiny-983f1562`).
- Step 6 (pilot, 1,000 images, Tesla T4, torch 2.14.1+cu130) — Tested and passed; `results/pilot_report.json`:

  | Model | FP32 img/s | FP16 img/s | FP16 = FP32 | Matched clean (FP32) | Official transform |
  |---|---|---|---|---|---|
  | ResNet-50 | 317.1 | 736.5 | 0.999 | 0.761 | 0.780 |
  | ViT-B/16 | 93.0 | 322.0 | 1.000 | 0.811 | 0.823 |
  | Swin-T | 213.1 | 442.5 | 1.000 | 0.787 | 0.826 |
  | ConvNeXt-T | 235.1 | 273.1 | 1.000 | 0.789 | 0.825 |

  `recommended_precision`: fp16. ResNet-50 is exactly at the 99.9% threshold (1 of 1,000 predictions differs).
  The pilot accuracies use only 1,000 images (standard error about 1.3 points), so check 12 is made on the
  full 10,000 images, not here.
- Step 4, third attempt: blur, digital and weather skipped as finished; noise.tar streaming. The T4 runtime stopped
  again partway through noise.tar (last saved output: 184,316 archive members after 29:42; Colab listed no running
  session afterwards). noise.tar never got its final name, so nothing partial is used.
- Step 4, fourth attempt (CPU runtime; the download does not need a GPU): Setup 18 passed, 1 skipped; blur, digital,
  weather skipped as finished; noise.tar streaming again from the start. The Chrome tab lost its connection after
  about 28 min, but the runtime kept running (a new tab showed "Resuming execution"). Result: 765,018 archive
  members in 1:25:06, `noise.tar: MD5 verified, 50,000 files kept` (gaussian_noise only: 5 severities x 10,000).
  Step 4 complete: all four archives MD5-verified.

**Third Colab session (2026-11-24, CPU runtime: "No backend with GPU available")**
- Setup: 18 passed, 1 skipped.
- Step 5 (`validate`): subset 10,000 images / 1,000 classes / 10 per class; all 31 condition files hold exactly
  the 10,000 subset names (no duplicates); all 10,000 matched-clean images are 224x224 — Tested and passed.
  Output ends with "all 31 conditions contain exactly the 10,000 subset files".
- Drive copy vs local master (MD5, from a Colab terminal): `src/` analysis, bootstrap, common, inference, metrics,
  models, visualisation, `reproduce.py`, `requirements.txt`, `tests/test_analysis.py`, `tests/test_metrics.py`
  identical. `src/prepare_dataset.py` differs only by the comment placement of the gzip patch (the local file with
  that comment moved gives the Drive MD5 exactly). `config.yaml` differed only in the precision line; the same line
  was set on Drive, and both files now have MD5 `0cfdb84f…`. `tests/test_pipeline.py` on Drive is older (Setup only);
  the Drive notebook's text cells still say `MyDrive/P50` (text only; the local notebook is the master).

**Fourth Colab session (2026-11-24/25, Tesla T4)**
- A T4 was assigned at about 23:36 after repeated requests (earlier the same evening: "No backend with GPU
  available" twice). The Kaggle route was prepared but not used (Kaggle did not work for Aayush).
- Setup: Drive mounted on the sixth sign-in window; `GPU 0: Tesla T4`; 18 passed, 1 skipped.
- Step 7 started about 23:59: the four weight files downloaded under the expected names (resnet50-0676ba61,
  vit_b_16-c867db91, swin_t-704ceda3, convnext_tiny-983f1562); conditions take about 1.5 min each.
- Step 7 finished 00:56: 31 conditions, 86–99 s each, "manifest: 31 files"; then `official`, "manifest: 32 files".
  `results/environment.txt`: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, Tesla T4.
- Step 8 (`reproduce.py`) on Colab: checksums OK for 32 prediction files, all tables, `summary.json` and figures written.
  Sanity results above (checks 6, 7, 11, 12, 13, 16). Results: `experiment_log.md`, 2026-11-25.

**Laptop check (2026-11-25, check 17)**
- `predictions/`, `results/` and `data/subset/` downloaded from the Drive project folder (two zips, 12.7 MB and
  2.9 MB) into the project folder. The SHA-256 manifest matched for all 32 prediction files.
- `python reproduce.py` on the laptop (Windows, CPU; Python 3.11.0, numpy 2.4.6, pandas 3.1.1, scipy 1.17.1,
  matplotlib 3.11.2) ran in 13 s: "checksums OK for 32 prediction files", the same main table and
  H1 contradicted / H2 supported / H3 contradicted.
- Compared with the Colab copy (line endings ignored): `summary.json` and 12 of the 13 tables are identical. In
  `classes_largest_drop.csv` the same ten classes and values appear, but American alligator and guacamole (both
  44.42 points) swap places: the two drops are equal, and the last floating-point bit differs between the two
  machines, so `nlargest` orders them differently. The four figures are redrawn (not byte-identical; different
  matplotlib version).
- `pytest`: 18 passed, 1 skipped.
- Fix (Aayush approved): `src/analysis.py` now ranks that table on the printed 2-decimal values and breaks ties by
  class label. Drops are multiples of 1/12 point, so rounding to 2 decimals never falls on a half-way case. After
  the fix, `reproduce.py` on the laptop gives `summary.json` and all 13 tables identical to the Colab copy (line
  endings ignored); `pytest`: 18 passed, 1 skipped. The Colab order (alligator before guacamole) is the one the
  tie-break gives, so the Colab results stay valid.
