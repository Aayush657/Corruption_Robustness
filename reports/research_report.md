# Beyond Clean Accuracy: Evaluating the Corruption Robustness of Pretrained Vision Models, with a Pre-registered Protocol for Corruption-Aware Fine-Tuning

Aayush Sharma · Extension of the UCS532 project "Do Robustness Rankings Hold?" · Report version 2026-12-05

> **Status of this report.** All experiments are executed. Section 13 reports the original study and new analyses of its
> saved predictions; Sections 14–16 report the training extension (groups A–D, 7 fine-tuning runs, run 2026-11-30 to
> 2026-12-05). The design in Sections 8–12 was frozen before any training. B and C have three seeds each, so the main
> C − B comparisons are confirmatory; D has one seed and its results are exploratory. No number in this report comes from
> the synthetic pipeline pilot. The original report (`UCS532_P50_1024170416_report.pdf`) is unchanged.

## 1. Abstract
Image classifiers are ranked by clean accuracy, yet deployed models see degraded images. We evaluate four frozen
torchvision ImageNet-1K checkpoints (ResNet-50, ViT-B/16, Swin-T, ConvNeXt-T) on the same 10,000 ImageNet validation
images under a matched clean condition and six ImageNet-C corruptions at five severities (1.24 M predictions). With
hypotheses fixed in advance and a paired image bootstrap with Holm correction, clean-accuracy orderings are not
preserved: 3 of 36 pairwise comparisons reverse significantly, ordering changes are more frequent at high severity
(2.0 vs 4.5 sign changes; difference 95% CI [2.0, 3.5]), and the clean-best model (ViT-B/16) does not lose the smallest
share of accuracy under contrast. New in this version: all verdicts and the same three reversals are unchanged under a
class-stratified bootstrap that matches the subset's 10-per-class design (intervals a median 8% narrower); ResNet-50
retains only 60.6% of its clean accuracy under corruption versus 72.5–77.7% for the other models and is the most
severity-sensitive model on five of six corruptions. We then ran a controlled experiment, specified before any
training, asking whether corruption-aware fine-tuning of ResNet-50 improves robustness relative to standard
fine-tuning, at what clean cost, and whether gains transfer to a held-out corruption type (motion blur) and held-out
families (brightness, contrast, JPEG). Fine-tuning for 6 epochs on 50,000 leakage-checked ImageNet training images,
corruption-aware training (C, 3 seeds) beats standard fine-tuning (B, 3 seeds) by 27.6 points on the two training
corruptions (95% CI [27.1, 28.0]) with no meaningful clean cost (−0.3 points, CI [−0.7, 0.1]). The gain transfers
partly: +4.0 points on held-out motion blur, but only +0.7 points on the held-out families, below our 1-point threshold
for a practically meaningful effect. Standard fine-tuning alone makes ResNet-50 *less* robust to Gaussian noise
(31.6% → 20.5%). An exploratory AugMix-style run (D, 1 seed) is the best group on both held-out categories (48.7% on
motion blur, 56.2% on held-out families) but gains little on the training corruptions.

## 2. Introduction
Benchmark leaderboards order models by accuracy on clean, curated test images. Practitioners implicitly assume that a
model that is better on clean images is also better when images are noisy, blurred or compressed. The original study
tested that assumption directly and found it false for specific model pairs and corruptions. A natural follow-up is
whether a model's robustness can be *improved* cheaply, and whether such improvements generalise beyond the distortions
used to obtain them. This report keeps the original study intact as the baseline and adds (i) sensitivity and
descriptive analyses of its predictions and (ii) a pre-registered training study and its results.

## 3. Motivation
Robustness claims are easy to overstate: a method trained on Gaussian noise and evaluated on Gaussian noise measures
memorised invariance, not general robustness; a method tuned on the test corruptions leaks information; single-seed
comparisons confuse training noise with effects. The extension is designed around these failure modes: a standard
fine-tuning control, a frozen holdout split, a dev split from the training data, multiple seeds, and paired statistics.

## 4. Research questions
| RQ | Question | Status |
|---|---|---|
| RQ1 | Do clean rankings of four frozen models hold under corruption? (original H1–H3) | Executed |
| RQ1+ | Do RQ1's verdicts depend on the resampling scheme? Retention, severity sensitivity, agreement | Executed (new) |
| RQ2 | Does corruption-aware fine-tuning beat standard fine-tuning on **seen** corruptions? (E1) | Executed: yes |
| RQ3 | Does it cost clean accuracy? (E2) | Executed: no meaningful cost |
| RQ4 | Does the gain transfer to a held-out type and to held-out families? (E3, E4) | Executed: type yes; families only slightly |
| RQ5 | Does accuracy fall more slowly with severity? (E5) | Executed: yes, on seen corruptions |
| RQ6 | Do fine-tuned models fail on the same images; are they calibrated? | Executed (descriptive) |

## 5. Related work
**Common corruptions.** ImageNet-C (Hendrycks & Dietterich, 2019) introduced 15 algorithmic corruptions at 5 severities
and the AlexNet-normalised mCE. Taori et al. (2020) showed that synthetic-corruption robustness does not necessarily
predict robustness to natural distribution shift — our conclusions are limited to synthetic corruptions.
**Architectures.** Transformers were reported to be more robust than CNNs in several studies (Bhojanapalli et al., 2021;
Paul & Chen, 2022), while Bai et al. (2021) found that with matched training recipes the gap largely disappears;
ConvNeXt (Liu et al., 2022) modernises CNNs with transformer-era recipes.
**Improving robustness.** Training on a single distortion tends to help on that distortion and transfer poorly to others
(Geirhos et al., 2018); Gaussian-noise augmentation can still improve many corruptions (Rusak et al., 2020). AugMix
(Hendrycks et al., 2020) mixes chains of simple operations and adds a Jensen–Shannon consistency loss, deliberately
excluding operations that overlap ImageNet-C; DeepAugment (Hendrycks et al., 2021) perturbs images through
image-to-image networks. Mintun et al. (2021) show that gains track the perceptual similarity between augmentations and
test corruptions — a direct motivation for our seen/held-out split.
**Calibration under shift.** Modern networks are often miscalibrated (Guo et al., 2017), and calibration degrades
under dataset shift (Ovadia et al., 2019).
**Statistics.** Percentile bootstrap (Efron & Tibshirani, 1993); Holm's step-down procedure (Holm, 1979).

## 6. Dataset and preprocessing
- **Evaluation (unchanged):** 10,000 ImageNet validation images (10 per class, seed 0), Hugging Face `ILSVRC/imagenet-1k`
  at a pinned revision; official ImageNet-C JPEGs (Zenodo 2235448, MD5-verified) for Gaussian noise, defocus blur,
  motion blur, brightness, contrast and JPEG compression at severities 1–5; a matched clean condition made with
  ImageNet-C's own resize-256 / crop-224 / JPEG-85 steps. 31 conditions.
- **Training (extension):** 55 images per class from the ImageNet **training** split of the same pinned dataset
  (50,000 train + 5,000 dev, seeded split), stored at shorter side 256. Leakage checks: training-split file-name form,
  no overlap with any of the 50,000 validation names, no byte-identical image (`src/extension/data.py`). All checks
  passed; four training images that were byte-identical to evaluation images were skipped and replaced by the next image
  of the same class.

## 7. Original baseline methodology (unchanged; `documentation/methodology.md`)
Four frozen checkpoints receive identical tensors (ImageNet mean/std, no resizing); FP16 inference chosen by a
pre-stated pilot rule (≥ 99.9% FP16/FP32 agreement). Paired image bootstrap (B = 2,000, seed 1) shared across models
and conditions; two-sided bootstrap p-values; Holm within pre-declared families; decision rules A1–A16 frozen on
2026-11-19 before the full run.

## 8. Corruption-aware training methodology (frozen 2026-11-30)
| Group | Description |
|---|---|
| A | frozen `ResNet50_Weights.IMAGENET1K_V1` |
| B | full fine-tuning; RandomResizedCrop(224) + flip; cross-entropy |
| C | as B, plus with probability 0.5 one seen corruption (Gaussian noise or defocus blur) at severity U{1..5} |
| D | as B, plus AugMix (official 9 operations, width 3, depth 1–3, severity 1, α = 1) with CE on the clean view + 12·JS |

Identical for B–D: starting checkpoint, data, 6 epochs, batch 128, SGD (momentum 0.9, weight decay 1e-4), cosine
schedule, one learning rate chosen once from {0.001, 0.003, 0.01} by Group B's dev top-1 after 2 epochs; seeds 0–2 for
B and C, seed 0 for D. Colour jitter is excluded so photometric corruptions stay unseen. Training-time corruptions use
ImageNet-C's severity parameters but are re-implementations (defocus without alias blur; no JPEG re-encoding).
Group D is AugMix-style fine-tuning, not a reproduction of the published 180-epoch AugMix model, and costs ~3x
forward/backward work per step.

**Learning rate.** The pre-declared pilot (Group B, seed 0, 2 epochs, dev split only) gave dev top-1 85.80% / 84.42% /
78.94% for LR 0.001 / 0.003 / 0.01, so LR = 0.001 for all groups. Caveat found while running: the dev images come from
the ImageNet training split that the pretrained weights were trained on, so dev accuracy partly rewards keeping the
original fit, which favours the smallest LR.

**Deviation (Group D only, decided 2026-12-03 after a crash; accepted by the author).** D's first run ran out of GPU memory (128 images × 3 AugMix
views = 384 images per forward pass on a 15 GB T4). D therefore uses gradient accumulation (`accum_steps: 2`): each batch
of 128 goes through the network as two halves of 64 and the gradients are summed before the single optimiser step.
Loss, batch size, learning-rate schedule and step count are unchanged; BatchNorm statistics are computed over 192
instead of 384 views and its running averages are updated twice per step. B and C are unaffected. D was also trained
on Kaggle (torch 2.11) rather than Colab (torch 2.14), because Colab's free GPU quota ran out.

## 9. Generalisation protocol (`documentation/generalization_protocol.md`)
Seen: Gaussian noise, defocus blur. Held-out type (seen family): motion blur. Held-out families: brightness, contrast,
JPEG — under both the project's grouping (photometric, compression) and the ImageNet-C paper's (weather, digital).
Frozen in `configs/extension/holdout_split.yaml` before any training; reported per category and per corruption.

## 10. Experimental settings
| Item | Original study | Extension |
|---|---|---|
| Hardware | Colab NVIDIA Tesla T4 (inference ~57 min) | A–C: Colab T4; D: Kaggle T4 (laptop CPU: 3.0 training images/s, infeasible) |
| Software | Python 3.13.16, torch 2.14.1+cu130 (Colab) | Colab: torch 2.14.1+cu130; Kaggle: torch 2.11.0+cu130; per run in `metadata.json` |
| Training time | — | per epoch: B ~5 min, C ~7–8 min (corruptions on 2 CPU cores), D ~14 min |
| Precision | FP16 (rule A10) | AMP FP16 training; FP16 evaluation for all groups |
| Seeds | subset 0, bootstrap 1 | split 0, training 0–2 (B, C) and 0 (D), bootstrap 3 |

## 11. Metrics
Original: clean and corrupted top-1, per-corruption accuracy, mCA, CE and mCE6 (subset-specific; **not comparable to
published mCE**), absolute and relative drop, flip rate, failure overlap (Jaccard vs independence), Kendall's τ.
Added: robustness retention (mCA / clean); severity slope (least-squares accuracy change per severity step); category
means (seen / held-out type / held-out families); top-5; ECE (15 equal-width bins); NLL; Brier (from p_y and Σp²);
prediction agreement; fixed/broken images relative to A; class-wise changes.

## 12. Statistical methodology
Original: unchanged. Extension: same paired bootstrap with a new seed; a group's value is the mean over its seeds;
intervals are conditional on the trained seeds and seed SD is reported separately. Families (Holm within each):
P = C − B on {clean, seen, held-out type, held-out families}; S1 = B − A; S2 = C − A; S3 = D − B and D − C; S4 = C − B
on severity slopes. Decision rules: E1/E3/E4 supported if the C − B difference is positive with Holm p < 0.05 and called
practically meaningful only if ≥ 1 point; E2 "clean trade-off" if C − B on clean is significantly negative, "no
meaningful clean cost" if its 95% interval lies above −1 point; E5 supported if C's seen-corruption slope is
significantly less negative. Fewer than three seeds ⇒ "exploratory". Class-stratified bootstrap = sensitivity only.

## 13. Baseline results (executed)
**Main table** (top-1 %, 10,000 images, 95% paired bootstrap intervals; reproduced identically on 2026-11-30):

| Model | Clean | Gauss. | Defocus | Motion | Bright. | Contrast | JPEG | mCA | mCE6* |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 74.57 [73.68, 75.39] | 31.63 | 38.72 | 38.80 | 68.64 | 39.11 | 54.12 | 45.17 [44.56, 45.75] | 72.05 |
| ViT-B/16 | 79.87 [79.10, 80.65] | 60.80 | 52.11 | 57.10 | 77.05 | 59.37 | 65.89 | 62.05 [61.39, 62.72] | 50.29 |
| Swin-T | 77.07 [76.25, 77.86] | 51.94 | 44.32 | 50.21 | 73.45 | 60.21 | 54.92 | 55.84 [55.15, 56.52] | 58.91 |
| ConvNeXt-T | 79.00 [78.23, 79.77] | 47.45 | 46.95 | 51.38 | 75.59 | 62.17 | 63.44 | 57.83 [57.18, 58.49] | 55.62 |

*mCE6: 6 corruptions, 10,000-image subset; not comparable to published mCE.

**Hypotheses.** H1 contradicted (3 of 36 Holm-significant reversals: under contrast Swin-T and ConvNeXt-T overtake
ViT-B/16; under Gaussian noise Swin-T overtakes ConvNeXt-T). H2 supported (N_low 2.0, N_high 4.5, difference CI
[2.0, 3.5]). H3 contradicted (under contrast ViT-B/16 loses 25.7% of its clean accuracy, Swin-T 21.9%, ConvNeXt-T 21.3%).

**Sensitivity (new).** Re-running H1–H3 with a class-stratified bootstrap (B = 2,000, seed 3) leaves every verdict and
the same three reversals unchanged (Holm p = 0.002, < 0.001, < 0.001 in both schemes); H2's interval is [2.0, 3.5] in
both. Stratified intervals are narrower by a median factor 0.917 (range 0.844–0.987), consistent with removing
between-class composition variance. Figure: `results/extension/baseline/graphs/interval_width_stratified_vs_image.png`.

**Retention and severity sensitivity (new, descriptive).**

| Model | Retention = mCA / clean (95% CI) | Slope, pts per severity step: Gauss. / Defocus / Motion / Bright. / Contrast / JPEG |
|---|---|---|
| ResNet-50 | 60.57% [60.01, 61.15] | −15.03 / −10.70 / −13.36 / −3.62 / −15.72 / −8.09 |
| ViT-B/16 | 77.69% [77.14, 78.21] | −9.64 / −9.64 / −10.18 / −1.83 / −13.79 / −4.95 |
| Swin-T | 72.45% [71.89, 73.05] | −12.31 / −11.50 / −11.45 / −2.27 / −9.23 / −6.93 |
| ConvNeXt-T | 73.20% [72.66, 73.76] | −14.14 / −11.89 / −12.57 / −1.93 / −9.87 / −5.13 |

Every slope interval is narrower than 0.6 points. ResNet-50 is the most severity-sensitive model on five of six
corruptions (defocus blur is the exception). ViT-B/16 retains the most, but its contrast slope (−13.79) is far steeper
than Swin-T's and ConvNeXt-T's — the same pattern that produces the H3 contradiction. Figures:
`retention_by_model.png`, `severity_slopes.png`.

## 14. Training results
All 7 runs finished 6 epochs (no early stopping, final checkpoint used). Final dev top-1: B 85.30 / 85.54 / 85.88,
C 85.50 / 85.34 / 85.52, D 84.32 (seeds 0 / 1 / 2). Group A evaluated through the new code agrees with the original
predictions on 100.00% of images in all 31 conditions. Source: `results/extension/training/`.

**Main table** (top-1 %, 10,000 test images; group mean over seeds; 95% image-bootstrap intervals given the seeds):

| Group | Clean | Gauss. | Defocus | Motion* | Bright.* | Contrast* | JPEG* | Seen | mCA6 | Retention |
|---|---|---|---|---|---|---|---|---|---|---|
| A frozen | 74.57 [73.77, 75.42] | 31.63 | 38.72 | 38.80 | 68.64 | 39.11 | 54.12 | 35.17 | 45.17 [44.59, 45.74] | 60.6% |
| B standard (3) | 74.87 [74.07, 75.70] | 20.50 | 41.37 | 39.37 | 67.29 | 41.99 | 50.81 | 30.94 | 43.55 [43.00, 44.08] | 58.2% |
| C corruption-aware (3) | 74.57 [73.78, 75.41] | **60.00** | **57.00** | 43.41 | 66.81 | 39.54 | 55.81 | **58.50** | **53.76** [53.13, 54.40] | **72.1%** |
| D AugMix-style (1) | 74.13 [73.31, 74.99] | 28.10 | 43.34 | **48.70** | 66.14 | **44.51** | **57.81** | 35.72 | 48.10 [47.48, 48.73] | 64.9% |

\*held out from C's training. Seed spread is small: SD across seeds ≤ 0.36 points for every category (B and C).
Figure: `results/extension/training/graphs/categories_by_group.png`.

**Pre-registered hypotheses, family P (C − B, Holm-corrected, 3 seeds each — confirmatory):**

| | Contrast | C − B (points) | 95% CI | Holm p | Verdict |
|---|---|---|---|---|---|
| E1 | seen corruptions | +27.56 | [27.12, 28.00] | < 0.001 | **supported**, practically meaningful |
| E2 | clean | −0.31 | [−0.67, 0.06] | 0.119 | **no meaningful clean cost** (CI above −1 point) |
| E3 | held-out type (motion blur) | +4.05 | [3.76, 4.35] | < 0.001 | **supported**, practically meaningful |
| E4 | held-out families | +0.69 | [0.50, 0.88] | < 0.001 | supported, **not** practically meaningful (< 1 point) |
| E5 | seen-corruption slope | +6.43 pts/step less steep | [6.19, 6.66] | < 0.001 | **supported** |

**Supporting families.** S1 (B − A): standard fine-tuning leaves clean accuracy unchanged (+0.30, n.s.) but *lowers*
seen-corruption accuracy by 4.24 points, mostly on Gaussian noise (31.6% → 20.5%); a plausible reason is that
fine-tuning at 224 px on clean crops sharpens the reliance on fine texture that noise destroys, but we did not test
this. S2 (C − A): +23.3 on seen, +4.6 on motion blur, no change on clean or held-out families. S4: C's severity slopes
are also slightly less steep than B's on the held-out type (+0.50) and families (+0.68).

**Calibration (descriptive, no tests).** On clean images all groups have ECE 3.4–4.0%. Under corruption, standard
fine-tuning makes ResNet-50 more over-confident: ECE on seen corruptions A 8.2%, B 18.6%, C 3.4%, D 5.6%; on held-out
families A 5.4%, B 8.6%, C 7.1%, D 3.2%. NLL on seen corruptions: A 3.53, B 5.08, C 1.80, D 3.46.

## 15. Unseen-corruption results
The gain from corruption-aware training shrinks with distance from the training corruptions:

- **Held-out type, same family (motion blur, a blur like defocus):** C beats B by 4.0 points (E3). That is real transfer
  but small next to the 27.6-point gain on the training corruptions.
- **Held-out families (brightness, contrast, JPEG):** C beats B by only 0.7 points (E4). Per corruption, C gains on JPEG
  (+5.0) but loses on contrast (−2.5) and brightness (−0.5) relative to B; against the frozen model A it has no
  significant gain at all (+0.09, Holm p = 1.0).
- **D (exploratory, 1 seed, family S3):** D − B is +9.3 points on motion blur and +2.8 on held-out families; D − C is +5.3
  and +2.1 on those, but −22.8 on the seen corruptions, and D − C on clean is −0.44 (n.s.). On contrast, the
  corruption where clean rankings broke in Section 13, D gains most over A (+5.4 points; B +2.9, C +0.4). Its intervals reflect image sampling only, not seed-to-seed variation, and D carries
  the gradient-accumulation deviation (Section 8), so these differences are hypotheses for a follow-up, not findings.

The pattern matches Geirhos et al. (2018) and Mintun et al. (2021): training on specific corruptions buys large gains
on those corruptions and on perceptually similar ones, little elsewhere, while a broad augmentation (D) spreads smaller
gains more widely.

## 16. Failure analysis
**Original (executed):** failure overlap between models is far above the independence baseline (e.g. Gaussian noise
severity 1, ResNet-50 vs ViT-B/16 error Jaccard 0.48 vs 0.18 expected if independent): models tend to fail on the same
images. **New (executed, descriptive):** prediction agreement between two models falls from 79–85% on matched clean
images to 49–64% under corruption (mean over 30 conditions); the three newer models agree with each other (63–64%)
more than with ResNet-50 (49–52%). Under corruption, a few classes stay below 20% accuracy for *every* model (e.g. "ice
cream", "garden spider", "maillot"; best model ≤ 11.7%), though with 10 images per class (≈ ±15 points per class) these
are illustrations, not findings.

**Extension (executed, descriptive).** *Fixed and broken images relative to A* (seed 0 of each group; % of images):

| Group | Seen: fixed / broken | Motion blur: fixed / broken | Held-out families: fixed / broken |
|---|---|---|---|
| B | 4.0 / 8.5 | 5.6 / 4.8 | 5.5 / 6.5 |
| C | 26.1 / 2.8 | 9.5 / 4.5 | 6.2 / 6.1 |
| D | 6.5 / 5.9 | 12.9 / 3.0 | 7.5 / 5.3 |

C's seen-corruption gain comes from fixing many images while breaking few; on the held-out families every group
fixes and breaks roughly equal numbers, which is why the net gains there are small. Fine-tuned models still fail
mostly on the same corrupted images as A (error Jaccard with A 0.73–0.82, seed 0; the exception is C on seen
corruptions, 0.58).
*Class-wise C − B changes* range from −6.0 points ("loupe") to +23.9 ("crib"); with 10 images per class these are
illustrations only (`class_changes_C_vs_B.csv`). *Grad-CAM* (`graphs/failure_examples_gradcam.png`, examples chosen by
a fixed rule: first images by subset order per category at Gaussian noise severity 3, never hand-picked): on images C
fixes, A's and B's heat maps spread over background and C's concentrate on the object (e.g. the fish in two "tench"
images); on the images all models get wrong, the three maps overlap and show no clear difference. Grad-CAM shows where the class score is
sensitive, not why the model decided (Adebayo et al., 2018), and six examples are not evidence of a general pattern.

## 17. Discussion
The baseline shows that "better on clean images" is not "better on degraded images", and that the conclusion does not
hinge on the resampling scheme. Two patterns motivate the training study: ResNet-50 has the most room to improve
(lowest retention, steepest slopes), and contrast is the corruption where clean rankings break, so it is a sensitive
held-out test for transfer. Because contrast, brightness and JPEG were held out as entire families, the training
study can separate "learned the training corruptions" from "became more robust". The answer for corruption-aware
fine-tuning is mostly the former: a large, clean-cost-free gain on noise and defocus, a modest gain on the related
motion blur, and almost nothing on unrelated families — contrast even gets slightly worse than with standard
fine-tuning. Two side results matter in practice. First, ordinary fine-tuning is not neutral: it cost 4 points on seen
corruptions and made the model more over-confident under shift, so a fine-tuned model should be re-tested for
robustness, not assumed to keep the pretrained model's. Second, the single AugMix-style run spread smaller gains across
every held-out corruption, which suggests that broad augmentation, not targeted corruptions, is the better bet when
test-time corruptions are unknown; this needs more seeds before it can be claimed.

## 18. Limitations
See `documentation/limitations.md`. Principal ones: subset with 6 of 15 corruptions; shared preprocessing; one checkpoint
per architecture; short, small-data fine-tune (6 epochs, 50 images per class); re-implemented training corruptions;
held-out ≠ unrelated; AugMix-style rather than AugMix; one fine-tuned architecture; only three seeds for B and C and
one for D; the learning rate was chosen on dev images from the pretraining split (Section 8); D used gradient
accumulation and a different platform and torch version; GPU training is not bit-deterministic and some runs were
resumed after Colab disconnects.

## 19. Conclusion
The original findings are reproduced exactly and are robust to the bootstrap scheme. In the pre-registered training
study, corruption-aware fine-tuning of ResNet-50 raised accuracy on its two training corruptions from 30.9% to 58.5%
(vs standard fine-tuning) at no meaningful clean cost, and transferred 4 points to a held-out blur but under 1 point to
held-out corruption families. Robustness gained this way is largely specific to what was trained on. An exploratory
AugMix-style run generalised better to held-out corruptions and is the natural next experiment, with more seeds.

## 20. References
- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., Kim, B. Sanity Checks for Saliency Maps. NeurIPS 2018.
- Bai, Y., Mei, J., Yuille, A., Xie, C. Are Transformers More Robust Than CNNs? NeurIPS 2021.
- Bhojanapalli, S., et al. Understanding Robustness of Transformers for Image Classification. ICCV 2021.
- Brier, G. W. Verification of Forecasts Expressed in Terms of Probability. Monthly Weather Review, 1950.
- Dosovitskiy, A., et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.
- Efron, B., Tibshirani, R. J. An Introduction to the Bootstrap. Chapman & Hall, 1993.
- Geirhos, R., Temme, C. R. M., Rauber, J., Schütt, H. H., Bethge, M., Wichmann, F. A. Generalisation in Humans and Deep Neural Networks. NeurIPS 2018.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. ICML 2017.
- He, K., Zhang, X., Ren, S., Sun, J. Deep Residual Learning for Image Recognition. CVPR 2016.
- Hendrycks, D., Dietterich, T. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019.
- Hendrycks, D., Mu, N., Cubuk, E. D., Zoph, B., Gilmer, J., Lakshminarayanan, B. AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty. ICLR 2020.
- Hendrycks, D., et al. The Many Faces of Robustness: A Critical Analysis of Out-of-Distribution Generalization. ICCV 2021.
- Holm, S. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics, 1979.
- Liu, Z., et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. ICCV 2021.
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., Xie, S. A ConvNet for the 2020s. CVPR 2022.
- Mintun, E., Kirillov, A., Xie, S. On Interaction Between Augmentations and Corruptions in Natural Corruption Robustness. NeurIPS 2021.
- Ovadia, Y., et al. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS 2019.
- Paul, S., Chen, P.-Y. Vision Transformers are Robust Learners. AAAI 2022.
- Rusak, E., et al. A Simple Way to Make Neural Networks Robust Against Diverse Image Corruptions. ECCV 2020.
- Russakovsky, O., et al. ImageNet Large Scale Visual Recognition Challenge. IJCV 2015.
- Selvaraju, R. R., et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017.
- Taori, R., et al. Measuring Robustness to Natural Distribution Shifts in Image Classification. NeurIPS 2020.
- TorchVision maintainers and contributors. TorchVision: PyTorch's Computer Vision library. 2016.
