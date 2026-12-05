# Limitations and future work

## Original study (unchanged; restated for completeness)
- 10,000-image subset (10 per class) and 6 of the 15 ImageNet-C corruptions; mCE6 is not comparable to published mCE.
- Shared ImageNet-C preprocessing (resize 256, crop 224, JPEG q85) lowers clean accuracy by 1.2–4.6 points compared
  with each model's own transform; the study compares these checkpoints under one protocol, not architectures in general.
- One checkpoint per architecture; no training-seed variation is possible for frozen torchvision weights.

## Extension: limitations of how it was run (all experiments done by 2026-12-05)
- **Learning rate chosen on a biased dev split.** The dev images come from the ImageNet training split, which the
  pretrained weights were trained on, so dev accuracy partly rewards keeping the original fit and favours the smallest
  LR (0.001 was chosen). A dev split from held-back validation images would have avoided this; Aayush kept 0.001 after
  reading the caveat.
- **Group D deviation.** D ran out of GPU memory and was trained with gradient accumulation (two halves of 64 images
  per step). BatchNorm statistics therefore come from 192 instead of 384 views, and its running averages update twice
  per step. D was also trained on Kaggle with torch 2.11 instead of Colab's torch 2.14. Both are documented in
  `extension_experiment_log.md`; neither applies to B or C.
- **D has one seed.** Its intervals cover image sampling only; D's results are exploratory.
- **Interrupted runs.** Colab's free GPU limit stopped several runs. Some were resumed from their last epoch checkpoint
  on a new runtime; resuming restores weights, optimiser, LR schedule and sample order, but GPU training is not
  bit-deterministic, so a resumed run is not bit-identical to an uninterrupted one. Runs with no saved epoch restarted
  from scratch; the stopped attempts are kept in `experiments/_interrupted_colab/`.
- CPU speed rules out local training: measured 3.0 images/s for a ResNet-50 training step on this laptop, i.e. 4.6 h per
  50,000-image epoch (`extension_experiment_log.md`). All training ran on free Colab and Kaggle T4 GPUs.

## Extension: limitations of the design itself
- **Small training budget.** 50 images per class for 6 epochs is a short fine-tune of a model pretrained on 1.28 M
  images for 90 epochs. Effects (positive or negative) may be smaller than with full-scale robust training such as the
  published AugMix model (180 epochs from scratch). Results answer "what does a short, affordable fine-tune do?".
- **Training images stored at shorter side 256.** RandomResizedCrop then works from 256-px images instead of full
  resolution; small crops are upsampled more than in standard ImageNet training.
- **Training-time corruptions are re-implementations.** Same algorithm and severity parameters as ImageNet-C for
  Gaussian noise; defocus blur skips the small alias blur. They are applied before normalisation without the JPEG
  re-encoding that every ImageNet-C file has. "Seen" therefore means same type and parameters, not the same files.
- **Held-out ≠ never related.** Motion blur shares the blur family with defocus blur; Gaussian-noise training may
  transfer to JPEG artefacts; AugMix's autocontrast/equalize/posterize relate to the held-out families. These are stated
  wherever held-out results are reported (`generalization_protocol.md` §3).
- **AugMix-style, not AugMix.** Group D follows the official operations and loss but fine-tunes briefly with a cosine
  schedule; it is not a reproduction of the published AugMix ResNet-50.
- **One architecture.** Only ResNet-50 is fine-tuned; whether ViT-B/16, Swin-T or ConvNeXt-T respond the same way is
  untested.
- **Seeds.** Three seeds per group (B, C) is the minimum for a spread estimate; the seed SD from 3 runs is itself very
  uncertain (it came out ≤ 0.36 points for every category). Bootstrap intervals are conditional on the trained seeds and
  do not include seed variation.
- **Near-duplicates.** The leakage check catches identical file names and byte-identical images, not near-duplicate
  photos that ImageNet's training and validation splits are known to share.
- **Grad-CAM** is coarse (7x7 for ResNet-50 layer4) and shows sensitivity, not causes; no attribution method is used
  for the transformer models (not technically justified within this scope).
- **Class-level tables** rest on 10 images per class (±15 pts standard error per class); they are descriptive only.
- **Dashboard** only displays saved files; it adds no analysis.

## Future work (in priority order)
1. Two more seeds for Group D, ideally without gradient accumulation (a GPU with more memory), to test whether its
   better held-out results hold — the most interesting open question from the results.
2. Choose the learning rate on a dev split that the pretrained weights have not seen.
3. Add the second split of the protocol as a named exploratory analysis.
4. Repeat the training extension for one transformer (Swin-T is the cheapest).
5. Evaluate on the remaining nine ImageNet-C corruptions (all held out for every group) to widen the unseen set.
