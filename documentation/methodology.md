# Methodology

Plain-language description of what the study does. The approved proposal (D1,
`P50_Corruption_Robustness_Proposal.pdf`) is the authority; this file records how it is implemented.

## 1. Question
For four pretrained ImageNet classifiers evaluated on identical images, does the accuracy
ordering seen on clean images still hold when the images are corrupted?

## 2. Pipeline
1. **Subset** (`src/prepare_dataset.py subset`): from the 50,000 validation images, sort each
   class's file names and draw 10 with a fixed seed (`config.yaml: subset.seed`) -> 10,000 images.
   Class index = position of the WordNet ID in sorted order (the torchvision convention).
2. **Corrupted images** (`imagenet_c`): the same 10,000 file names are taken from the official
   ImageNet-C JPEGs (Zenodo 2235448) for 6 corruptions x 5 severities. Corruptions are never regenerated.
3. **Matched clean images** (`clean_source`, `matched_clean`): the original validation JPEGs go
   through the same steps as ImageNet-C, minus the corruption: torchvision `Resize(256)` (PIL
   bilinear) on the shorter side, `CenterCrop(224)`, save as JPEG quality 85 with `optimize=True`
   (verified against `make_imagenet_c.py` in github.com/hendrycks/robustness, 2026-11-16).
4. **Inference** (`src/inference.py run`): each of the 31 conditions is decoded once; the same
   uint8 tensor is fed to all four models. Shared preprocessing: [0, 1] scaling, ImageNet mean/std,
   no resizing. Models are frozen (`eval()`, no gradients). One CSV of per-image predictions per condition.
5. **Reference only** (`src/inference.py official`): clean accuracy with each model's own
   torchvision transform on the original JPEGs. Never used in the paired comparison.
6. **Analysis**: all metrics, intervals and tests are computed from the saved prediction files.

## 3. Statistics
- Paired bootstrap: B = 2,000 resamples of image indices (seed `analysis.bootstrap_seed`), each
  applied to all models and all conditions at once. 95% percentile intervals.
- Two-sided bootstrap p-value = 2 x min(fraction <= 0, fraction >= 0), capped at 1.
- Holm step-down correction within each pre-declared family.
- Primary tests use severity-averaged accuracy per corruption (6 per pair, not 30).

## 4. Analysis decisions fixed before results — FROZEN 2026-11-19
D1 leaves a few details open. These are the most literal readings of D1, written down before any
result exists. They were approved by Aayush and frozen on 2026-11-19, after the pilot and before the
full run (see `experiment_log.md`), and are not changed afterwards.

| # | Decision |
|---|---|
| A1 | **Pairs.** The 6 unordered pairs of the four models. In each pair, f is the model with the higher point-estimate matched-clean accuracy, so Δ0 > 0. |
| A2 | **Clean tie.** A pair is a clean tie if the 95% bootstrap interval of Δ0 contains 0 (an endpoint exactly at 0 counts as containing it). |
| A3 | **H1 family and rule.** One two-sided bootstrap p-value of Δ_c per (non-tie pair, corruption); Holm over all of them (36 minus 6 per tie pair). A significant reversal = point estimate Δ_c < 0 (opposite sign to Δ0) and Holm-adjusted p < 0.05. Δ_c exactly 0 is not a reversal. |
| A4 | **H2 counts.** All 6 pairs (clean ties included, since D1 does not exclude them) x 6 corruptions. At severity s a combination counts as changed if Δ_{c,s} x Δ0 < 0 (strictly opposite signs, matching D1's definition of a reversal; zero = no change). N_low = mean of the counts at s = 1, 2; N_high = mean at s = 4, 5. The statistic N_high − N_low is recomputed completely inside each bootstrap sample (including the sign of Δ0 in that sample). Supported if the 95% interval is above 0, contradicted if below 0, otherwise inconclusive. |
| A5 | **H3.** "Top model" = highest point-estimate matched-clean accuracy. For each corruption c and each other model g: d = R̄_c(top) − R̄_c(g), with R̄_c the severity-averaged relative drop. Holm over the 18 two-sided bootstrap p-values. Contradicted if any d > 0 (g loses a smaller share) with Holm-adjusted p < 0.05. |
| A6 | **p = 0.** With B = 2,000 the smallest non-zero p-value is 0.001; p = 0 is reported as "p < 0.001", never as exactly zero. |
| A7 | **Flip rate** denominator = all 10,000 images (D1: "fraction of images that are correct on clean but wrong"). |
| A8 | **Kendall's τ** = tau-a over the four models, clean accuracy vs severity-averaged accuracy per corruption. Descriptive only. |
| A9 | **Severity check.** A curve is non-monotone wherever A_{c,s+1} > A_{c,s}. Such cases are reported and investigated, never removed. |
| A10 | **Precision.** FP16 only if all four models agree with FP32 on >= 99.9% of the 1,000 pilot images (matched clean); otherwise FP32 for all models, so precision is identical across the comparison. |
| A11 | **Pilot images** = the first subset image (sorted file name) of every class: 1,000 images, all classes. |
| A12 | **CE.** CE_c = mean_s(1 − A_cs) / E_c^AlexNet, AlexNet values in `config.yaml` (severity-averaged errors, source cited there). mCE over our 6 corruptions is labelled "not comparable to published mCE" wherever it appears. |
| A13 | **Family averages** (ablation 2) = plain mean over the corruptions in the family and the 5 severities (blur = defocus + motion; photometric = brightness + contrast). |
| A14 | **Largest degradations** (ablation 3) = all 30 corrupted conditions ranked by absolute drop, per model. |
| A15 | **Failure overlap** (ablation 4) = Jaccard index |F_f ∩ F_g| / |F_f ∪ F_g| between two models' sets of flipped images (and, separately, of misclassified images), per condition. It is shown next to the value expected if the two models failed independently, p_f p_g / (p_f + p_g − p_f p_g), so "same images or different ones" can be judged. Descriptive. |
| A16 | **Classes** (ablation 6) = per class, clean accuracy minus mean accuracy over the 30 corrupted conditions, averaged over the four models; the ten largest are listed. Descriptive (10 images per class). |

## 5. Baseline vs research extension (decided 2026-11-16: Option A, proposal unchanged)
- **Baseline:** the standard ImageNet-C evaluation of the four checkpoints: clean and corrupted
  top-1 accuracy, per-corruption Corruption Error (normalised by AlexNet) and mCE over our six
  corruptions, with ResNet-50 V1 as the classic reference CNN. Where published values exist they
  are compared qualitatively only, because our numbers come from a 10,000-image subset and six of
  the fifteen corruptions.
- **Research extension:** the paired, uncertainty-aware test of whether clean accuracy orderings
  reverse under corruption (H1), become less stable at high severity (H2), and whether the most
  accurate model also loses the smallest share of its accuracy (H3).
- **Not done (stated as a limitation):** the catalogue's robustness intervention (AugMix or
  DeepAugment); a convolution–attention hybrid model. Swin-T is a hierarchical transformer.
  ConvNeXt-T, Swin-T and ViT-B/16 are within 1.45 points of each other in published clean
  accuracy (81.07–82.52%) and serve as the approximately accuracy-matched group.
