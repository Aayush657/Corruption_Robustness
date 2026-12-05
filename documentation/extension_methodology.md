# Extension methodology — corruption-aware fine-tuning (FROZEN 2026-11-30)

This file fixes the design of the extension **before any extension result exists**. It does not change the
original study: its hypotheses H1–H3, decision rules A1–A16, models, subset, predictions and bootstrap stay
exactly as in `methodology.md`. Anything decided after a result is seen is logged in
`extension_experiment_log.md` as a separate, exploratory change.

Status words used in every extension document:
**Implemented and verified** (code + passing tests + run on the intended data) · **Implemented, synthetic
test only** · **Pilot tested** · **Planned** · **Blocked** (missing data or compute).

## 1. Research question
Original study (RQ1, unchanged): do clean accuracy rankings of four frozen checkpoints hold under corruption?

Extension: *Can fine-tuning with corruption-aware augmentation improve a pretrained ResNet-50's accuracy on
ImageNet-C corruptions, what does it cost on clean images, and does any gain carry over to corruption types and
families that were not used during training?*

| RQ | Question | Where answered |
|---|---|---|
| RQ1 | Baseline robustness of four frozen models | original study (+ sensitivity analyses in §8) |
| RQ2 | Does corruption-aware fine-tuning beat standard fine-tuning on the **seen** corruptions? | E1 |
| RQ3 | Does it cost clean accuracy? | E2 |
| RQ4 | Does the gain transfer to a held-out **type** (same family) and to held-out **families**? | E3, E4 |
| RQ5 | Does it make accuracy fall more slowly with severity? | E5 |
| RQ6 | Do the fine-tuned models fail on the same images? Are they calibrated? | descriptive (§7) |

## 2. Model
ResNet-50, torchvision `ResNet50_Weights.IMAGENET1K_V1` (`resnet50-0676ba61.pth`), the same checkpoint as the
original study. Reasons: it is the original study's least robust model (largest room for improvement), the
cheapest of the four to train, and the standard backbone of the robustness literature (AugMix and DeepAugment
report ResNet-50 results). All four original models remain in the baseline comparison. Only ResNet-50 is
fine-tuned; a second architecture is out of scope unless compute remains (priority 6).

The full network is fine-tuned (all parameters trainable, BatchNorm in training mode during training). The
1000-class head is kept, because the training labels are the same 1000 ImageNet classes.

## 3. Experimental groups
| Group | Name | Start | Training augmentation | Loss |
|---|---|---|---|---|
| A | Frozen pretrained | the checkpoint itself, no training | — | — |
| B | Standard fine-tuning | same checkpoint | RandomResizedCrop(224) + horizontal flip | cross-entropy |
| C | Corruption-aware fine-tuning | same checkpoint | B's augmentation, then with probability 0.5 one **seen** corruption (§5) at a severity drawn uniformly from 1–5 | cross-entropy |
| D | AugMix (priority 5) | same checkpoint | B's augmentation, then AugMix (official ImageNet defaults, §6) | cross-entropy on the clean view + 12 x Jensen–Shannon consistency |

B is the control for C: it isolates the effect of the extra corruption augmentation from the effect of simply
training more on ImageNet. A shows what fine-tuning itself does. Colour jitter is deliberately **not** in B,
because it would expose B and C to brightness/contrast-like changes and contaminate the held-out families.

## 4. Data and leakage control
- **Training data:** ImageNet-1K **training** split, from the same pinned Hugging Face dataset as the original
  study (`ILSVRC/imagenet-1k`, revision `49e2ee26f3810fb5a7536bbf732a7b07389a47b5`, files `data/train-*.parquet`).
  Gated: the author's own accepted terms and token are needed.
- **Training subset:** 55 images per class (50 train + 5 dev). The train-split shards are read in sorted file order
  and the first 55 images of every class are kept (`src/extension/data.py prepare`). Within each class the 55 are split
  50/5 with a seeded permutation (`split_seed = 0`). Images are stored resized so the shorter side is 256 px (JPEG
  quality 90) to keep the training tar small (an efficiency deviation from full-resolution RandomResizedCrop;
  documented as a limitation). Total 55,000 images.
- **Dev split** (5,000 images, ImageNet *train* split): used for validation curves and the learning-rate choice only.
  Dev preprocessing = Resize(256) + CenterCrop(224) (no JPEG step).
- **Final evaluation:** the original 10,000-image subset under the original 31 conditions (official ImageNet-C files and
  matched clean), evaluated **once** per final checkpoint. It is never used for training, tuning, early stopping or
  checkpoint selection.
- **Leakage checks (code, fail hard):** every training/dev file name must have the ImageNet train form
  `n########_<number>.JPEG`; none may appear in `val_labels.csv` or `subset_10k.csv`; train and dev are disjoint.
  Optional: SHA-256 of every training image vs every original subset image (catches byte-identical duplicates only;
  near-duplicates between ImageNet train and val are a known issue and are not checked).
  *Amendment 2026-11-30, before any training run:* the first real build found 4 training images byte-identical to
  evaluation images. Such images are now skipped while building (the next image of the same class in shard order is
  used), so the subset keeps 55 images per class; the hard check above still runs on the result.
- Class index = position of the WordNet ID in sorted order, the same convention as the original study; the HF integer
  label must agree (checked, as in the original `labels` step).

## 5. Training-time corruptions
Seen corruptions (frozen in `generalization_protocol.md`): **Gaussian noise** and **defocus blur**.
The training-time versions are the re-implementations already in `demo.py` (`demo.CORRUPTIONS`), which use the
severity parameters of the official `make_imagenet_c.py`:
- Gaussian noise: σ = [0.08, 0.12, 0.18, 0.26, 0.38] on [0,1] pixels, clipped — same algorithm as ImageNet-C.
- Defocus blur: normalised disk kernel of radius [3, 4, 6, 8, 10]. **Difference:** ImageNet-C also smooths the disk
  with a small Gaussian ("alias blur", σ 0.1–0.5) and uses OpenCV `filter2D`; the re-implementation skips the alias blur
  and uses reflect padding. Visually very close, not identical.
- Both are applied to the 224x224 crop on [0,1] floats, after flip and before normalisation, so the corrupted image is
  never JPEG-re-encoded (ImageNet-C files are JPEG q85 after corruption — another small difference).
Random choices (apply or not, which corruption, which severity, the noise itself) come from a NumPy generator seeded
by `(seed, epoch, sample index)`, so the augmented sample does not depend on the number of data-loader workers.
**The official ImageNet-C JPEGs are used only for evaluation; no training image is an ImageNet-C file.**

## 6. AugMix (Group D)
Implemented from the official code (`google-research/augmix`, `augmentations.py` and `imagenet.py`, read 2026-11-30):
- operations: autocontrast, equalize, posterize, rotate, solarize, shear_x, shear_y, translate_x, translate_y
  (the default list; the official code excludes color, contrast, brightness and sharpness because they overlap
  ImageNet-C). Magnitudes as in the official helpers, with `IMAGE_SIZE = 224`;
- width k = 3 chains, depth 1–3 per chain (random), severity 1 (ImageNet default), chain weights ~ Dirichlet(1,1,1),
  skip weight m ~ Beta(1,1), `x_augmix = (1 − m)·preprocess(x) + m·Σ w_i·preprocess(chain_i(x))`;
- training sample = (clean, augmix_1, augmix_2); loss = CE(clean logits) + 12 · mean of KL(p_i ‖ M) over the three
  views, M = clamp(mean of the three softmaxes, 1e-7, 1) — the official Jensen–Shannon term.
Deviations: fine-tuning from a pretrained checkpoint for a few epochs instead of training from scratch for 90/180;
cosine LR schedule (shared with B and C) instead of step decay; random numbers from the seeded generator instead of
the global NumPy state. **So Group D is "AugMix-style fine-tuning", not a reproduction of the published AugMix model.**
Caveat for generalisation: autocontrast/equalize change contrast and brightness statistics, and posterize quantises
colours (related to compression). D's results on "held-out" corruptions are therefore not zero-shot in a strict sense.

## 7. Metrics
All original metrics are reused unchanged from `src/metrics.py`. Added (`src/extension/metrics.py`):

| Metric | Definition | Purpose |
|---|---|---|
| Aggregates | clean = matched clean; **seen** = mean accuracy over the 10 seen conditions; **held-out type** = mean over motion blur s1–5; **held-out families** = mean over brightness, contrast, JPEG s1–5; mCA6 = mean over all 30 | the quantities the hypotheses are about |
| Top-5 accuracy | true class among the 5 highest probabilities | standard ImageNet metric; less sensitive to near-synonym classes |
| ECE | 15 equal-width bins of top-1 confidence; Σ_b (n_b/N)·|acc_b − conf_b| | calibration under shift |
| NLL | mean −log p(true class) (p clamped at 1e-12) | quality of the full predictive distribution |
| Brier | mean Σ_k (p_k − 1[k = y])² = 1 − 2 p_y + Σ_k p_k² | proper scoring rule, bounded |
| Robustness retention | mCA6 / clean accuracy | share of clean accuracy kept under corruption |
| Severity slope | least-squares slope of accuracy against severity 1–5, averaged over the corruptions of a category (pts per severity step) | RQ5 |
| Agreement | fraction of images with the same predicted class for two models in one condition | RQ6 |
| Fixed / broken | images wrong for A but right for C (fixed) and right for A but wrong for C (broken), per condition | RQ6 |
| Error Jaccard | reused from the original A15 definition | RQ6 |

To compute ECE/NLL/Brier/top-5 without storing 1000 probabilities per image, prediction schema **v2** stores, per
image: the v1 columns plus `run_id, group, seed, confidence (max p), p_true, sum_p_sq, top5_correct`. Brier and NLL
are exact from these three numbers. v1 files are not changed.

## 8. Statistics
- **Paired image bootstrap** exactly as the original (counts matrix shared by all checkpoints and conditions), with
  B = 2,000 and a new seed, `bootstrap_seed = 3`, so the original samples are not reused.
- **Group value with several seeds** = mean over that group's seeds of each checkpoint's accuracy (not an ensemble).
  Bootstrap intervals of a group difference therefore describe image-sampling uncertainty **given these training
  seeds**. Seed-to-seed variation is reported separately (per-seed values, SD, and whether every seed has the same sign).
- **Comparison families, Holm within each family, α = 0.05** (pre-declared; nothing else is tested):

| Family | Contrasts | m |
|---|---|---|
| P (primary) | C − B on clean, seen, held-out type, held-out families | 4 |
| S1 | B − A on the same four | 4 |
| S2 | C − A on the same four | 4 |
| S3 (if D exists) | D − B and D − C on the same four | 8 |
| S4 | C − B on the severity slope of seen, held-out type, held-out families | 3 |

- **Decision rules (fixed now):**
  - E1 (RQ2) supported if C − B on *seen* > 0 with Holm p < 0.05 (family P).
  - E2 (RQ3) "clean trade-off" if C − B on *clean* < 0 with Holm p < 0.05; "no meaningful clean cost" if the 95%
    interval lies entirely above −1.0 pt (non-inferiority margin 1 point, chosen now); otherwise "inconclusive".
  - E3 (RQ4a) supported if C − B on *held-out type* > 0 with Holm p < 0.05.
  - E4 (RQ4b) supported if C − B on *held-out families* > 0 with Holm p < 0.05.
  - E5 (RQ5) supported if C − B on the *seen* slope > 0 (less negative) with Holm p < 0.05 (family S4).
  - For E1/E3/E4 an effect is called **practically meaningful** only if the point estimate is at least +1.0 point.
  - With fewer than 3 seeds per group the verdicts are labelled **exploratory (single seed)**.
- **Class-stratified bootstrap (sensitivity only):** each sample redraws, within every class, as many images as the
  class has (10), with replacement; shared across models and conditions. It is run (a) on the original study's H1–H3
  statistics and (b) on family P. It matches the design (the subset was drawn per class) and removes the random
  variation of class composition, so intervals are expected to be similar or slightly narrower. It **never replaces**
  the original image-level results: if a verdict differs, both are reported and the original stands.
- p = 0 is reported as p < 0.001 (B = 2,000; same convention as A6).

## 9. Optimisation and budget (identical for B, C, D)
| Setting | Value |
|---|---|
| Optimiser | SGD, momentum 0.9, weight decay 1e-4 on all parameters (as in torchvision's ResNet-50 recipe) |
| Batch size | 128 (images; D processes 3 views per image) |
| Epochs | 6 (fixed; the final epoch is the evaluated checkpoint — no early stopping, so budgets are equal) |
| LR schedule | cosine from the base LR to 0 over all steps, no warm-up |
| Base LR | chosen **once** from {0.001, 0.003, 0.01} by Group B's dev top-1 after a 2-epoch pilot (seed 0), then used for every group and seed |
| Precision | mixed precision (FP16 autocast + GradScaler) on CUDA; FP32 on CPU |
| Seeds | 0, 1, 2 for B and C (priority 4); seed 0 for D (priority 5) |
| Evaluation precision | FP16 on GPU for every group, including A (same as rule A10) |

Compute is matched in images seen and optimiser steps. D costs about 3x the forward/backward work per step; this is
reported, not corrected. Early stopping is implemented (optional `patience`) but disabled here, because stopping
groups at different epochs would give them different budgets.

## 10. Consistency check of the new evaluator
Group A is re-evaluated by the new evaluator. Its top-1 predictions must agree with the original v1 predictions on
at least 99.9% of images in every condition (the A10 threshold), otherwise the evaluator is considered wrong and no
extension result is reported. The extension compares A, B, C, D only through the new evaluator, so all groups share
one code path.

## 11. Compute plan and execution order
1. CPU: synthetic tests and an end-to-end synthetic pilot (training → checkpoint → resume → predictions → analysis).
2. Colab T4: prepare the training subset (stream train shards until every class has 55 images).
3. Colab: LR pilot (B, 2 epochs, 3 LRs) → freeze the LR in `configs/extension/full_resnet50.yaml` and the log.
4. Colab: B and C, seed 0 → evaluation (31 conditions) → first exploratory analysis.
5. Colab: seeds 1, 2 → confirmatory analysis. 6. D seed 0 if time remains.
Rough cost estimate (not measured; to be replaced by pilot measurements): ~5–8 min per epoch for B/C on a T4,
~15–20 min per epoch for D, ~15 min per checkpoint for the 31-condition evaluation.

## 12. What changed during execution (added 2026-12-05; the design above is left as frozen)
- **LR pilot caveat:** dev images come from the ImageNet training split that the pretrained weights saw, which favours
  the smallest LR. LR 0.001 was chosen by the rule above and kept by Aayush after reading the caveat.
- **Evaluator fix before any training result:** the first Group A run failed the 99.9% agreement rule because exact FP16
  logit ties were broken differently (`topk` instead of `argmax`). Fixed to `argmax` (test X30); Group A then agreed
  100.00% in all 31 conditions.
- **Group D gradient accumulation** (`accum_steps: 2` in `configs/extension/full_resnet50.yaml`): 3 × 128 views ran
  out of memory on a 15 GB T4. Optimiser batch, loss, LR schedule and step count are unchanged; BatchNorm sees 192
  views per forward pass instead of 384 and updates its running averages twice per step (test X32). B and C unaffected. Accepted by
  Aayush on 2026-12-05.
- **Platforms:** A–C on Colab T4 (torch 2.14.1); D on a Kaggle T4 (torch 2.11.0) after Colab's free GPU quota ran out.
- **Measured cost** (replaces the estimate in Section 11): per epoch B ~5 min, C ~7–8 min, D ~14 min (on Kaggle); about
  10 min to evaluate one checkpoint on the 31 conditions.
- Results: `reports/research_report.md`, Sections 14–16; day-by-day record: `extension_experiment_log.md`.
