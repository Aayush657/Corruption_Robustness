# Experiment log

Entries in order. Every run, setting, outcome and decision (including Aayush's approvals).

## 2026-11-16 — Project discovery (AI assistant, Claude)

**Documents read in full:** D1 proposal (9 pages); D2 course brief (16 pages; file named UCS636,
content says CS-UCS532); D3 Track A note (as quoted in the project prompt).

**Local machine:** Windows 11, Intel i7-13620H (10 cores / 16 threads), 15.7 GB RAM, Intel UHD
graphics only (no CUDA GPU), 33 GB free on C:, Python 3.11.0. No LaTeX installed.
-> Local machine is for development and CPU tests only; full inference needs a GPU (Colab T4).

**Sources verified:**
- Zenodo record 2235448 (ImageNet-C): licence CC-BY-4.0; archive sizes and MD5s copied into
  `config.yaml` from the Zenodo API. Total of the four archives we need: 50.24 GB.
- Zenodo supports HTTP Range (resume). Speed from this laptop: ~1.8 MB/s over 15 s while a pip
  install was running (≈ 8 h for 50 GB; Colab expected to be faster, not yet measured).
- Official generation code `ImageNet-C/create_c/make_imagenet_c.py`: severity parameters for all
  six corruptions match D1 Table 1 exactly. Pipeline: `trn.Resize(256)`, `trn.CenterCrop(224)`,
  corruption, `Image.fromarray(np.uint8(img)).save(path, quality=85, optimize=True)`. File names
  are kept, folders are `<corruption>/<severity>/<wnid>/`. Gaussian noise uses an unseeded RNG, so
  regenerating would not reproduce the release (another reason to use the released JPEGs).
- The robustness README lists a Google Drive mirror of ImageNet-C (fallback if Zenodo is slow).
- AlexNet reference errors are NOT in the current robustness repository. They are in
  `google-research/augmix/imagenet.py` (ALEXNET_ERR, comment: "taken from
  https://github.com/hendrycks/robustness"); used by `compute_mce` as severity-averaged errors.
- torchvision 0.29.2 weight metadata: file names, parameter counts and accuracies match D1
  Table 2 exactly (resnet50-0676ba61.pth 76.13; vit_b_16-c867db91.pth 81.072;
  swin_t-704ceda3.pth 81.474; convnext_tiny-983f1562.pth 82.52). Official transforms: resize
  256/256/232 bicubic/236, crop 224; all four use mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).
  For reference: ResNet50_Weights.IMAGENET1K_V2 = resnet50-11ad3fa6.pth, 80.858%.
- Hugging Face `ILSVRC/imagenet-1k` is gated and stored as Parquet (14 validation shards). Whether
  the Parquet keeps original file names (needed to match ImageNet-C) is not yet verified.
- Released robust checkpoints exist (Google Drive links, not downloaded): AugMix ResNet-50
  (google-research/augmix README: 180 epochs, 77.53% clean, mCE 65.3 as reported there);
  DeepAugment and DeepAugment+AugMix ResNet-50 (hendrycks/imagenet-r README).

**Decisions (implementation only, no methodology change):**
- ImageNet-C archives are streamed (never stored), MD5 checked on the fly, with automatic resume
  via HTTP Range after network errors. Each condition is stored as one tar on Drive.
- Seeds: subset seed 0, bootstrap seed 1 (fixed now, before any data exists).

**Tests:** see `testing.md`. 13 unit/pipeline tests passed; CPU smoke test with the four real
checkpoints on synthetic images passed (230 s including weight download). Local test environment:
Python 3.11.0, torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy 2.4.6, pandas 3.1.1, Pillow 13.0.0.

**AugMix detail (for Option B):** the official code's default operation list excludes the four
operations it marks as overlapping ImageNet-C (color, contrast, brightness, sharpness); `--all-ops`
turns them on. The README does not say which setting the released 180-epoch weights used.

**Pending decisions from Aayush:** see `PROJECT_STATE.md`. Until then the proposal is followed unchanged (Option A).

## 2026-11-16 — Decision: Option A (Aayush)
Aayush chose **Option A (no change)** for discrepancies C1–C3.
- No intervention (AugMix/DeepAugment) is evaluated; no model is added. The four models stay as in D1.
- Report framing: **baseline** = the standard ImageNet-C evaluation (per-corruption CE normalised by
  AlexNet, mCE over our six corruptions) of the four checkpoints, with ResNet-50 V1 as the reference
  CNN, compared qualitatively with published values where they exist (always with the subset caveat).
  **Research extension** = the paired, uncertainty-aware ordering-reversal analysis (H1–H3), which
  D2 lists as acceptable ("a new analysis… a metric the field under-reports").
- The report must state openly that the catalogue's intervention (AugMix/DeepAugment) was not
  tested, and that Swin-T is a hierarchical transformer, not a convolution–attention hybrid.
- C3 implied by Option A: no ResNet-50 V2 or hybrid model is added.

## 2026-11-16 — ImageNet route: Hugging Face (Aayush)
Aayush chose Hugging Face `ILSVRC/imagenet-1k` for the clean validation images and labels.
- Pinned in `config.yaml` to commit `49e2ee26f3810fb5a7536bbf732a7b07389a47b5` (the latest on
  2026-11-16). The validation split is 14 parquet files, 6.69 GB in total (file list read from the public
  HF API without signing in; the files themselves need Aayush's token).
- File names are **still unverified**. The original HF loading script stored `image.path` as the
  original name plus the WordNet ID, e.g. `ILSVRC2012_val_00000001_n01751748.JPEG`. The code does not
  trust this and checks it when it runs:
  1. every name must have exactly that form, or the `labels` step stops with a clear error;
  2. the WordNet ID in each name must agree with HF's integer label (= position in sorted WordNet-ID
     order) for all 50,000 images;
  3. extraction and `validate` then require the ImageNet-C files `<wnid>/<filename>` to equal the
     subset exactly, a third, independent check of names and classes;
  4. the official-transform accuracy (testing check 12) would expose re-encoded or mismatched images.
- Code: new step `prepare_dataset labels --src <parquet folder>`; `clean_source --src` also accepts the
  parquet folder. Colab driver: `notebooks/colab_run.ipynb`; the token is read only from Colab
  Secrets (`HF_TOKEN`).
- Bug found while writing the notebook: `matched_clean` crashed if `<data_root>/conditions/` did not
  exist yet (before, it only worked after `imagenet_c`). Fixed: it now creates the folder.

## 2026-11-16 — Answers from Aayush
- Solo project: the contribution statement names Aayush only.
- Report: PDF only (no DOCX), references on a separate page after the main text. No demo video.
- `CLAUDE.md` stays out of the GitHub repository (it is git-ignored).
- Analysis rules A1–A16: Aayush will review them before the pilot freeze.

## 2026-11-16 — First Colab run (steps 1–4)
- No free T4 GPU was available ("Failed to assign a backend"), so the data steps run on a CPU runtime;
  only the pilot and the full run need the GPU. This does not change any result.
- Steps 1–3 passed on the real data: the Hugging Face file names have the expected form and agree with HF's labels
  for all 50,000 images; the fixed subset (seed 0) is written to `data/subset/subset_10k.csv`.
- Step 4 bug: the ImageNet-C archives are gzip-compressed despite their `.tar` names; fixed (`mode="r|*"`),
  test extended to a gzip archive (see testing.md). Download speed from Zenodo on Colab about 5 MB/s, so the
  50 GB stream takes roughly 2.5–3 hours.

## 2026-11-19 — Pilot and precision (rule A10)
- Pilot on a Tesla T4, 1,000 images (first subset image of every class); numbers in testing.md and
  `results/pilot_report.json`.
- FP16/FP32 agreement: ResNet-50 0.999, ViT-B/16 1.000, Swin-T 1.000, ConvNeXt-T 1.000. Rule A10 (stated before the
  pilot: FP16 only if every model agrees on >= 99.9%) gives **FP16 for all four models**; `config.yaml` updated.
  ResNet-50 is exactly at the threshold. The rule is applied as written; it is not revisited after seeing this.
- Expected GPU time of the full run from the pilot's FP16 speeds: 31 x 10,000 images per model, about 54 minutes of
  model time in total, plus reading the condition files from Drive.
- The rest of A1–A16 is frozen once Aayush has reviewed it, before the full run.

## 2026-11-19 — A1–A16 frozen (Aayush)
- Aayush approved the analysis decisions A1–A16 (methodology.md §4) unchanged. They are frozen from now on,
  before any full-run prediction exists. Only pilot numbers (1,000 matched-clean and official-transform
  images, no corruption) had been seen at this point.

## 2026-11-24 — Step 4 complete; no T4 available; GPU fallback plan
- noise.tar: 765,018 archive members in 1:25:06, MD5 verified, 50,000 files kept (gaussian_noise, 5 severities).
  All four ImageNet-C archives are now verified.
- Colab could not assign a T4 ("No backend with GPU available"; again on a fresh request about 22:25 local time). Setup and step 5 (`validate`) run on a CPU
  runtime instead; they need no GPU. Step 7 waits for a GPU.
- Laptop CPU benchmark (FP32, random 224x224 input, batch 32, 10 threads, local test environment): ResNet-50 8.5,
  ViT-B/16 3.1, Swin-T 6.5, ConvNeXt-T 8.3 images/s, i.e. about 62 h for 4 models x 310,000 images. A CPU run is
  therefore not a practical fallback, and it would also break the frozen FP16 setting (A10).
- Fallback order for step 7 (no methodology change in any of them):
  1. retry the free T4 later; `run` saves one CSV per condition and skips finished ones, so several short GPU
     sessions add up to the full run (about 54 min of model time);
  2. another GPU on Colab (L4/A100 with paid compute units; Aayush's decision, since it costs money);
  3. Kaggle Notebooks (free T4), which needs the condition files copied out of Drive first.
  Whatever GPU is used is recorded in `results/environment.txt`. If conditions end up on different GPU types, this
  is stated in the report (all four models still see each condition on the same GPU).

## 2026-11-24 — Step 7 moves to Kaggle (Aayush)
- Aayush chose fallback 3 (Kaggle Notebooks, free T4) after Colab twice had no GPU. No methodology change: same
  code, config (FP16, batch 128), images and commands; only the machine differs (recorded in `results/environment.txt`).
- `kaggle/upload_from_colab.py` (run on Colab): copies the 31 condition files, `clean_source.tar` and the code from
  Drive into a **private** Kaggle dataset, with an MD5 list. `kaggle/run_on_kaggle.py` (run in the Kaggle notebook):
  re-checks every MD5, runs `validate`, writes `environment.txt`, then `inference run` and `inference official`.
  Archives carry a `.bin` suffix during transfer because Kaggle unpacks uploaded archives.
- Dry run of the upload on fake data with the Kaggle command stubbed: 33 files, copies byte-identical, MD5 list
  correct, all files map back to the paths the pipeline reads — Tested and passed. The real transfer is checked
  by the MD5 comparison and `validate` on Kaggle.
- The Kaggle API token is kept only in Colab Secrets (`KAGGLE_API_TOKEN`).

## 2026-11-25 — Full run (step 7) and analysis (step 8) on a Colab T4
- A free Colab T4 was assigned at about 23:36 on 2026-11-24; the Kaggle route was not needed. Step 7 ran 23:59–00:56
  with the frozen settings (FP16, batch 128). All numbers below are printed by `reproduce.py` from the saved
  prediction files (checksums OK for 32 files), with the analysis rules A1–A16 as frozen on 2026-11-19.
- Main table (top-1 %, 10,000 images; clean = matched clean; 95% bootstrap intervals in brackets; mCE6 over our six
  corruptions, not comparable to published mCE):

  | Model | Clean | Gauss. noise | Defocus | Motion | Brightness | Contrast | JPEG | mCA | mCE6 |
  |---|---|---|---|---|---|---|---|---|---|
  | ResNet-50 | 74.57 [73.68, 75.39] | 31.63 | 38.72 | 38.80 | 68.64 | 39.11 | 54.12 | 45.17 [44.56, 45.75] | 72.05 |
  | ViT-B/16 | 79.87 [79.10, 80.65] | 60.80 | 52.11 | 57.10 | 77.05 | 59.37 | 65.89 | 62.05 [61.39, 62.72] | 50.29 |
  | Swin-T | 77.07 [76.25, 77.86] | 51.94 | 44.32 | 50.21 | 73.45 | 60.21 | 54.92 | 55.84 [55.15, 56.52] | 58.91 |
  | ConvNeXt-T | 79.00 [78.23, 79.77] | 47.45 | 46.95 | 51.38 | 75.59 | 62.17 | 63.44 | 57.83 [57.18, 58.49] | 55.62 |

- Matched-clean order: ViT-B/16 > ConvNeXt-T > Swin-T > ResNet-50. With each model's own official transform on the
  original JPEGs the subset order is ConvNeXt-T 82.49 > Swin-T 81.69 > ViT-B/16 81.04 > ResNet-50 76.53 (published
  order). The ImageNet-C-style preprocessing lowers clean accuracy by 1.17 (ViT-B/16) to 4.62 (Swin-T) points.
- **H1: contradicted.** 36 tests (no clean ties), 3 significant reversals after Holm:
  contrast ViT-B/16 vs Swin-T (Δ0 = +2.80 pts [2.18, 3.45], Δc = −0.84 [−1.33, −0.33], p = 0.001, Holm 0.002);
  contrast ViT-B/16 vs ConvNeXt-T (Δ0 = +0.87 [0.27, 1.51], Δc = −2.80 [−3.31, −2.32], p < 0.001, Holm < 0.001);
  Gaussian noise ConvNeXt-T vs Swin-T (Δ0 = +1.93 [1.35, 2.53], Δc = −4.49 [−4.96, −4.03], p < 0.001, Holm < 0.001).
- **H2: supported.** N_low = 2.0, N_high = 4.5, N_high − N_low = 2.5, 95% interval [2.0, 3.5].
- **H3: contradicted.** Top model ViT-B/16. Under contrast its relative drop (0.2567) is larger than Swin-T's (0.2188;
  difference 0.0379 [0.0307, 0.0452]) and ConvNeXt-T's (0.2130; 0.0437 [0.0367, 0.0511]), both Holm p < 0.001.
- Sanity: shuffled labels 0.09–0.14%; no non-monotone severity step; official transform within 1.5 points of
  published for all four models. Environment: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, Tesla T4.

## 2026-11-25 — Outputs copied to the laptop; check 17
- Aayush approved the download. `predictions/`, `results/`, `data/subset/` came from the Drive project folder; all
  32 prediction checksums match. `reproduce.py` on the laptop gives the same main table and verdicts; one
  descriptive table orders two tied classes differently (details in testing.md, "Laptop check"). No result changes.
- Aayush approved a tie-break for `classes_largest_drop.csv` (A16, descriptive): rank on the printed 2-decimal
  values, ties by class label. It changes only the order of tied rows, not which hypothesis tests run, thresholds
  or verdicts. After it, the laptop reproduces all 13 data files from Colab exactly. The Drive copy of
  `src/analysis.py` is still the old one (not needed: the Colab table already has the tie-break order).
