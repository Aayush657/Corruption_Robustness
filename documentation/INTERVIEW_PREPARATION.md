# Interview preparation

Questions an ML researcher or engineer is likely to ask, with answers that match **what the code does and what has
actually been run** (as of 2026-12-05). Golden rule: quote only numbers from `results/extension/training/` and the
report; say "exploratory" whenever you talk about Group D (one seed). Never present synthetic-pilot numbers as results.

## A. The project in 60 seconds
"I compared four frozen ImageNet classifiers — ResNet-50, ViT-B/16, Swin-T, ConvNeXt-T — on the same 10,000 validation
images under six ImageNet-C corruptions at five severities. The question was whether the clean-accuracy ranking holds.
I fixed hypotheses and decision rules before running, used a paired bootstrap with Holm correction, and found three
significant ranking reversals — for example, ViT-B/16 is best on clean images but Swin-T and ConvNeXt-T beat it under
contrast. I then checked that the verdicts survive a class-stratified bootstrap, which they do. The extension asks
whether corruption-aware fine-tuning of ResNet-50 helps, at what clean cost, and whether it transfers to held-out
corruption types and families. I pre-registered it and ran it with a standard-fine-tuning control and three seeds:
training on noise and defocus gained 27.6 points on those corruptions with no meaningful clean cost, 4 points on the
held-out motion blur, but under 1 point on unrelated corruption families. So the robustness was mostly specific to
what it was trained on."

## B. Original study
**Q: What exactly was your research question?** Whether the ordering of models by clean accuracy is preserved under
common corruptions (H1), whether changes are more frequent at high severity (H2), and whether the most accurate clean
model also loses the smallest share of its accuracy (H3).

**Q: Why these four models?** One classic CNN (ResNet-50), one plain transformer (ViT-B/16), one hierarchical
transformer (Swin-T) and one modernised CNN (ConvNeXt-T), all with official torchvision ImageNet-1K weights. Three of
them are within ~1.5 points of each other in published clean accuracy, so ranking changes are plausible. I compare
these *checkpoints*, not architecture families in general — the training recipes differ too.

**Q: Why freeze the models?** The question is about the published checkpoints as they are. Freezing (eval mode, no
gradients) makes inference deterministic up to hardware precision and makes the comparison paired and fair.

**Q: What is ImageNet-C?** The ImageNet validation set with 15 synthetic corruptions at 5 severities (Hendrycks &
Dietterich, 2019), generated after resize-256/crop-224 and saved as JPEG q85. I used the released files, not
regenerated ones — Gaussian noise in the official script uses an unseeded RNG, so regeneration would not match.

**Q: How did you preprocess?** A "matched clean" condition with the same resize/crop/JPEG-85 steps but no corruption,
so clean vs corrupted differ only by the corruption. All four models get identical tensors (ImageNet mean/std). This
costs 1.2–4.6 clean points vs each model's official transform; I report both.

**Q: What are mCA and mCE6?** mCA = accuracy averaged over corruptions and severities. CE = a corruption's mean error
divided by AlexNet's error on it; mCE6 averages CE over my six corruptions. Because it is a 10,000-image subset with 6 of
15 corruptions, mCE6 is **not comparable** to published mCE (e.g. 76.7 for ResNet-50). Mine is 72.05 for ResNet-50.

**Q: Explain your bootstrap.** Resample the 10,000 images with replacement 2,000 times; compute every accuracy in each
resample; the 2.5–97.5 percentiles give a 95% interval. "Paired" means the same resample is used for all models and
conditions, so per-image difficulty cancels in differences. I store resamples as count vectors so all accuracies are
one matrix product. A unit test checks the bootstrap SE against the binomial formula √(p(1−p)/n).

**Q: How did you get p-values?** Two-sided bootstrap p = 2·min(share of resampled differences ≤ 0, share ≥ 0). With
B = 2,000 the smallest non-zero value is 0.001, so 0 is reported as "< 0.001".

**Q: Why Holm?** 36 tests for H1. Without correction, about 1.8 false positives would be expected even if nothing were
real. Holm controls the family-wise error rate and is more powerful than Bonferroni. The family was fixed in advance.

**Q: What did you find?** H1 contradicted: 3 of 36 significant reversals (contrast: Swin-T and ConvNeXt-T overtake
ViT-B/16; Gaussian noise: Swin-T overtakes ConvNeXt-T). H2 supported: 2.0 sign changes at severities 1–2 vs 4.5 at 4–5,
difference interval [2.0, 3.5]. H3 contradicted: under contrast ViT-B/16 loses 25.7% of its clean accuracy, Swin-T
21.9%, ConvNeXt-T 21.3%.

**Q: How do you know the pipeline is right?** Shuffled labels give 0.09–0.14% (chance is 0.1%); official-transform
accuracy is within 1.5 points of torchvision's published numbers; accuracy falls at every severity step; synthetic
studies with planted reversals are recovered; every prediction file has a SHA-256 checksum; the whole analysis
reproduces from the predictions in seconds (re-verified identical on 2026-11-30).

## C. Added analyses on the original predictions (real results)
**Q: Why a class-stratified bootstrap?** The subset was drawn as exactly 10 images per class. The image-level bootstrap
lets a resample over- or under-represent classes; stratifying (redrawing 10 within each class) matches the design.
**Result:** all verdicts and the same three reversals hold; intervals are a median 8% narrower. I kept the original as
the reported analysis because it was declared first — the stratified one is a sensitivity check, and it agrees.

**Q: Anything else new?** Robustness retention (mCA/clean): ResNet-50 61%, ViT-B/16 78%, Swin-T 72%, ConvNeXt-T 73%.
Severity slopes: ResNet-50 is the most severity-sensitive model on five of six corruptions (−15.7 points per step
under contrast). Prediction agreement between models drops from ~80–85% on clean images to ~49–64% under corruption.

## D. The extension
**Q: What is the extension's question?** Can corruption-aware fine-tuning improve ResNet-50's robustness, what does it
cost on clean images, and does it transfer to corruptions not used in training?

**Q: Why ResNet-50?** The least robust of the four (most room to improve), cheapest to train, and the standard
backbone in the robustness literature.

**Q: What are the groups and why do you need B?** A frozen; B standard fine-tune; C standard + corruption augmentation;
D AugMix (optional). If C beats A, it could just be extra training — B has identical training except the corruptions,
so C − B isolates the augmentation effect. C − B is the primary contrast.

**Q: How do you prevent data leakage?** Training data come from the ImageNet *training* split; the dev split for the LR
choice is also from the training split; the 10,000 validation images are evaluated once per final checkpoint and never
used for tuning or checkpoint selection. The code asserts training file names look like training files, do not appear
among the 50,000 validation names, and (on Colab) are not byte-identical to any evaluation image. Limitation:
near-duplicates across splits are not detected.

**Q: Explain your generalisation protocol.** Train on Gaussian noise and defocus blur only. Motion blur is a held-out
*type* in a *seen family* (blur); brightness, contrast and JPEG are held-out *families* — under both the paper's grouping
and mine. The split was frozen in a file before any training. I would not call a motion-blur gain "zero-shot".

**Q: Why not use colour jitter in the baseline?** It changes brightness and contrast, which are held-out families. It
would contaminate the unseen set for both B and C.

**Q: Are your training corruptions the same as ImageNet-C?** Same algorithm and severity parameters for Gaussian noise;
defocus blur uses the same disk radii but skips the small alias blur; no JPEG re-encoding at training time. So "seen"
means same type and parameter range, not the same files. Evaluation always uses the official files.

**Q: Explain AugMix.** (See LEARNING_GUIDE Part 8.) Three random chains of 1–3 simple operations, mixed with Dirichlet
weights, blended with the original via a Beta weight; loss = CE on the clean view + 12·Jensen–Shannon divergence
between clean and two AugMix views, which enforces consistent predictions. My version uses the official operations and
loss but fine-tunes briefly with a cosine schedule, so I call it AugMix-style fine-tuning, not a reproduction. It costs
~3x compute per step; I report that instead of hiding it.

**Q: How do you choose hyperparameters fairly?** One LR pilot on the dev split (Group B, 2 epochs, three LRs, best dev
top-1, ties to the smaller LR); the chosen LR is then used for every group and seed. Fixed 6 epochs, no early stopping,
so all groups get the same number of updates.

**Q: What statistics will you use?** The same paired bootstrap, new seed, B = 2,000. A group's value is the mean over
its seeds. Pre-declared families: P (C − B on clean, seen, held-out type, held-out families; Holm over 4), S1–S4. Decision
rules E1–E5 written before any result, a 1-point practical threshold and a 1-point clean non-inferiority margin.
Seed-to-seed variation is reported separately because it is a different source of uncertainty from image sampling.

**Q: What results do you have for the extension?** C − B (3 seeds each, Holm-corrected): seen corruptions +27.6 points
[27.1, 28.0]; clean −0.3 [−0.7, 0.1], so no meaningful cost; held-out motion blur +4.0 [3.8, 4.4]; held-out families
+0.7 [0.5, 0.9], significant but below the 1-point threshold I fixed in advance. C's accuracy also falls 6.4 points per
severity step less steeply on the seen corruptions. Seed spread was tiny (SD ≤ 0.36 points).

**Q: Anything surprising?** Standard fine-tuning (B) made ResNet-50 *worse* on Gaussian noise (31.6% → 20.5%) and more
over-confident under corruption (ECE on seen corruptions 8.2% → 18.6%) without changing clean accuracy. So fine-tuning
is not neutral for robustness. And the one AugMix-style run (D) was best on both held-out categories (48.7% on motion
blur vs C's 43.4%), but it has one seed, so it's a lead, not a finding.

**Q: Does that match prior work?** Yes: Geirhos et al. (2018) found poor transfer between distortion types, and
Mintun et al. (2021) relate transfer to augmentation–corruption similarity — motion blur is similar to defocus blur;
contrast and brightness are not.

**Q: What went wrong while running it, and how did you handle it?** Colab's free GPU limit cut runs off several times
(resumed from the last epoch checkpoint); a top-k tie-break bug made Group A disagree with the original predictions on
tied logits (caught by the 99.9% agreement rule, fixed to argmax, tested); Group D ran out of GPU memory, so I used
gradient accumulation and reported it as a deviation; and when Colab refused GPUs, D ran on Kaggle with every data file
checked by MD5 against the Drive copy.

## E. Engineering
**Q: How does resumption work?** After every epoch I save model, optimiser, scheduler, AMP scaler, epoch and history
atomically. Augmentation randomness depends only on (seed, epoch, sample index) and the shuffle order on (seed, epoch),
so a resumed run continues exactly. A test kills a run mid-training and checks the final weights match an uninterrupted run.

**Q: Why mixed precision?** ~2x speed and half the memory on a T4. GradScaler scales the loss so FP16 gradients do not
underflow. FP16 evaluation was justified in the original study by ≥ 99.9% FP16/FP32 agreement on a pilot.

**Q: How do you make sure your new evaluator matches the old one?** Group A is re-evaluated through it; its predictions
must agree with the original predictions on ≥ 99.9% of images in every condition, or nothing is reported.

**Q: How did you store probabilities without 1,000 numbers per image?** For Brier and NLL you only need p(true class)
and Σ_k p_k², plus max probability for ECE and a top-5 flag — four numbers per image.

## F. Limitations (say these before you are asked)
Subset and 6 corruptions (mCE6 not comparable); shared preprocessing lowers clean accuracy; one checkpoint per
architecture; short fine-tune with 50 images/class; LR chosen on dev images from the pretraining split (biased towards a
small LR); re-implemented training corruptions; "held-out" is not "unrelated"; AugMix-style, not AugMix, with one seed
and gradient accumulation; one architecture; 3 seeds give a rough SD; Grad-CAM shows sensitivity, not cause.

## G. Questions to be ready for (practice out loud)
1. If your C − B difference on seen corruptions is +0.4 points with p < 0.001, is that a success? (Statistically yes,
   practically no — below the 1-point threshold fixed in advance.)
2. Why might stratified intervals be narrower? (They remove class-composition variance; classes differ a lot in difficulty.)
3. What would you change with 10x more compute? (Full training set, more epochs, more seeds, a transformer, all 15 corruptions.)
4. What would make you distrust a result? (Group A disagreeing with the original predictions; a leakage check failing;
   seeds disagreeing in sign; dev curves showing divergence.)
5. How is your work different from just running AugMix's released model? (Controlled, paired, pre-registered comparison
   on the same subset, with a standard-fine-tuning control and an explicit held-out-family protocol.)
