# Learning guide — understand and own this project

Written for a CSE undergraduate who knows Python and basic linear algebra/probability, and is moving into ML and
computer vision. Read it in order. Each part says **what it is**, **why it matters here**, **where it is in the code**,
and ends with questions to test yourself. Nothing here claims a result that has not been produced. The training
extension (Parts 6–9) has been run (2026-11-30 to 12-05); its results are in `reports/research_report.md`,
Sections 14–16, and summarised at the end of Part 9.

---------------------------------------------------------------------------------------------------------------------
## Part 1 — Image classification and the models

### 1.1 Image classification
An image is a tensor of shape (3, H, W): three colour channels of H x W pixels, stored as integers 0–255. A classifier
f maps it to a score (a *logit*) for each of K classes; here K = 1000 ImageNet classes. Softmax turns logits z into
probabilities: p_k = exp(z_k) / Σ_j exp(z_j). The predicted class is argmax_k p_k. **Top-1 accuracy** = fraction of
images whose predicted class is the true class. **Top-5 accuracy** = fraction whose true class is among the five
highest probabilities (useful on ImageNet, where "laptop" vs "notebook" are separate classes).

Preprocessing in this project (`src/inference.py:predict`): uint8 → divide by 255 → subtract the ImageNet mean and
divide by the ImageNet std per channel. The network was trained on inputs normalised this way, so it must see them
the same way at test time.

### 1.2 CNNs and ResNet
A convolution slides a small learned filter (e.g. 3x3) over the image, computing a weighted sum at each position.
Early layers learn edges and colours, deeper layers learn textures, parts and objects. Pooling/striding shrinks the
spatial size while the number of channels grows.

**ResNet** (He et al., 2016) adds *skip connections*: each block outputs x + F(x) instead of F(x). Gradients can then
flow straight through the identity path, which makes 50+ layer networks trainable. ResNet-50 has 4 stages of
"bottleneck" blocks (1x1 → 3x3 → 1x1 convolutions), ~25.6 M parameters, and ends with global average pooling and a
fully connected layer to 1000 logits. For a 224x224 input its last stage (`layer4`) produces 2048 maps of 7x7 —
that is the layer Grad-CAM uses.

**BatchNorm** normalises each channel with the batch mean/variance during training and keeps running averages for
test time. This is one reason **`model.train()` vs `model.eval()`** matters (Part 6.4).

### 1.3 Vision Transformer (ViT-B/16)
Cut the 224x224 image into 16x16 patches (14 x 14 = 196 patches), flatten and linearly embed each patch into a
768-dimensional token, add position embeddings and a [CLS] token, then apply 12 transformer layers of multi-head
self-attention. Self-attention lets every patch look at every other patch from the first layer (a global receptive
field), whereas a CNN grows its receptive field gradually. ViTs have weak built-in image biases and need large data
or strong training recipes.

### 1.4 Swin Transformer (Swin-T)
A hierarchical transformer: attention is computed inside local windows (cheap), windows are *shifted* in alternate
layers so information crosses window borders, and patches are merged between stages so the feature maps shrink like a
CNN's. It is a transformer with CNN-like locality and hierarchy — **not** a convolution–attention hybrid (the original
report says so explicitly).

### 1.5 ConvNeXt (ConvNeXt-T)
A pure CNN "modernised" with transformer-era design choices: large 7x7 depthwise convolutions, LayerNorm, GELU,
inverted bottlenecks, fewer activation/normalisation layers, and transformer-style training recipes. It shows that
much of the transformer advantage came from the recipe, not from attention itself.

### 1.6 Pretrained models
All four are torchvision `IMAGENET1K_V1` checkpoints trained on ImageNet-1K's 1.28 M training images. The original
study **freezes** them (`src/models.py`: `model.eval()` and `requires_grad_(False)`): no weight changes, so the
comparison measures the published checkpoints themselves.

**Self-test:** Why does the original study feed every model identical tensors? (Answer: paired comparison — any
difference is due to the model, not to preprocessing; `src/inference.py` decodes each condition once.) Why is Swin-T
not a hybrid? What does `layer4` output for a 224 input?

---------------------------------------------------------------------------------------------------------------------
## Part 2 — Robustness, distribution shift, ImageNet-C

### 2.1 Distribution shift
A model is trained on samples from a distribution P_train and tested on P_test. Accuracy on held-out data from the
*same* distribution measures generalisation; accuracy when P_test differs (new camera, weather, compression) measures
**robustness to distribution shift**. Common corruptions are one controlled kind of shift: the object is the same, the
image quality is worse.

### 2.2 ImageNet-C (Hendrycks & Dietterich, ICLR 2019)
15 corruptions x 5 severities applied to the 50,000 ImageNet validation images, after Resize(256)+CenterCrop(224), and
saved as JPEG quality 85. Groups in the paper: noise, blur, weather, digital. This project uses 6 (Gaussian noise,
defocus blur, motion blur, brightness, contrast, JPEG) on a 10,000-image subset. Parameters (from the official
`make_imagenet_c.py`, verified):

| Corruption | Severity 1 → 5 | What it does |
|---|---|---|
| Gaussian noise | σ = .08 .12 .18 .26 .38 | add N(0, σ²) to [0,1] pixels, clip |
| Defocus blur | disk radius 3 4 6 8 10 (+ small alias blur) | convolve with a normalised disk |
| Motion blur | (radius, σ) = (10,3) (15,5) (15,8) (15,12) (20,15), angle ∈ [−45°, 45°] | ImageMagick motion blur |
| Brightness | +.1 … +.5 on the HSV V channel | brighter, washed out |
| Contrast | c = .4 .3 .2 .1 .05 | (x − mean)·c + mean |
| JPEG | quality 25 18 15 10 7 | re-encode |

**Matched clean** (`src/prepare_dataset.py:matched_clean_jpeg`): the same resize/crop/JPEG-85 steps *without* a
corruption, so "clean vs corrupted" differs only by the corruption. Clean accuracy is therefore 1–5 points below each
model's published number — expected, and documented.

### 2.3 Metrics of the original study (`src/metrics.py`)
- A0 = matched-clean accuracy; A_cs = accuracy under corruption c at severity s.
- Absolute drop D = A0 − A_cs; relative drop R = D / A0 (share of clean accuracy lost).
- Per-corruption accuracy = mean over the 5 severities; **mCA** = mean over corruptions.
- **CE_c** = mean_s(1 − A_cs) / (AlexNet's error on c); **mCE6** = mean CE over our 6 corruptions. AlexNet
  normalisation makes "easy" and "hard" corruptions comparable. **mCE6 is on a subset with 6 of 15 corruptions and must
  never be compared with published mCE.**
- Flip rate = fraction of images right on clean but wrong when corrupted.
- Failure overlap = Jaccard index of two models' error sets, shown next to the value expected if errors were independent.

### 2.4 Metrics added by the extension (`src/extension/metrics.py`)
- **Robustness retention** = mCA / clean. Real result: ResNet-50 60.6%, ViT-B/16 77.7%, Swin-T 72.5%, ConvNeXt-T 73.2%.
- **Severity slope** = least-squares slope of accuracy vs severity 1–5:
  slope = Σ(s − s̄)(a_s − ā) / Σ(s − s̄)². Real result: ResNet-50 loses 15.7 points per severity step under contrast.
- **Category means** for the generalisation protocol: seen / held-out type / held-out families (Part 7).
- Calibration metrics — Part 5.

**Self-test:** Why is relative drop needed in addition to absolute drop? (A model with low clean accuracy cannot lose
many absolute points.) Why can't mCE6 be compared with the 76.7 mCE often quoted for ResNet-50?

---------------------------------------------------------------------------------------------------------------------
## Part 3 — The bootstrap, paired comparisons and Holm (the statistical core)

### 3.1 The problem
We measured accuracy on 10,000 images. If we had drawn a different 10,000, the number would differ. How much? And when
model f beats model g by 0.8 points, is that more than sampling noise?

### 3.2 The bootstrap (Efron & Tibshirani, 1993)
Treat the sample as a stand-in for the population. Draw N images **with replacement** from our N images, recompute the
statistic, and repeat B times. The spread of the B values approximates the sampling distribution.
- 95% **percentile interval**: the 2.5th and 97.5th percentiles of the B values (`src/bootstrap.py:percentile_ci`).
- Sanity check (a test in the repo): for accuracy 0.75 on 10,000 images, the binomial standard error is
  √(0.75·0.25/10,000) = 0.0043, and the bootstrap reproduces it.

Implementation trick: a resample is stored as a vector of **counts** (how often each image was drawn). The resampled
accuracy is then a weighted mean, Σ_i count_i · correct_i / N, computed for all models and conditions at once by one
matrix product (`bootstrap_accuracy`).

### 3.3 Why "paired"
The same counts are used for **every model and every condition** in a sample. So if a hard image is drawn twice, it is
drawn twice for every model. The difference A_f − A_g is computed inside each sample, and the shared image difficulty
cancels out. Paired intervals for differences are much narrower than comparing two separate intervals — that is what
makes 1-point differences detectable with 10,000 images.

### 3.4 Bootstrap p-value
For a difference d with bootstrap samples d_b: p = 2 · min(fraction of d_b ≤ 0, fraction of d_b ≥ 0), capped at 1.
It asks: how often does the resampled difference land on the "wrong" side of zero? With B = 2,000 the smallest non-zero
p is 0.001, so p = 0 is reported as p < 0.001 (rule A6).

### 3.5 Multiple comparisons and Holm (Holm, 1979)
Testing 36 differences at α = 0.05 would give ~1.8 false positives on average if nothing were real. Holm's step-down
method controls the family-wise error rate (probability of *any* false positive ≤ α): sort the m p-values ascending;
multiply the i-th smallest (i = 0, 1, …) by (m − i); make the adjusted values non-decreasing; cap at 1; reject where the
adjusted p < α. It is uniformly more powerful than Bonferroni (which multiplies all by m). Hand example in
`tests/test_metrics.py`: p = [0.01, 0.04, 0.03, 0.005] → adjusted [0.03, 0.06, 0.06, 0.02].

**Pre-declared families** matter: you choose which tests belong together *before* seeing results; otherwise you could
pick the grouping that makes something significant.

### 3.6 Class-stratified bootstrap (added, `src/extension/stats.py:stratified_counts`)
The subset was *designed* as exactly 10 images per class. The ordinary bootstrap ignores this: one resample may contain
14 images of "warthog" and 6 of "crayfish". The stratified bootstrap redraws 10 images **within each class**, so every
resample keeps the design. This removes the variation due to class composition, so intervals are expected to be equal
or narrower. It is the more faithful model of how the subset was drawn; the image-level one is slightly conservative.

**Real result:** with the stratified bootstrap, every H1–H3 verdict and the same three reversals hold; intervals are a
median 8% narrower (ratio 0.917). Because nothing changes, the original conclusions are not an artefact of the
resampling scheme. The original image-level analysis remains the reported one (it was declared first).

### 3.7 Three different uncertainties — never mix them
1. **Image sampling** (which 10,000 images): the bootstrap.
2. **Training randomness** (which seed): only visible by training several times; summarised by mean/SD over seeds.
3. **Measurement noise** of the hardware (FP16 vs FP32, GPU kernels): tiny here; checked by the FP16 agreement rule A10.
The extension reports (1) as intervals and (2) separately as a seed table. With 3 seeds the SD estimate itself is rough.

### 3.8 Effect size vs significance
With 10,000 paired images, a 0.3-point difference can be "significant". Significance says the difference is probably
not zero; it does not say it matters. The extension therefore pre-declares a practical threshold (1 point) and a
clean-accuracy non-inferiority margin (1 point).

**Self-test:** Why must the counts be shared across models? Compute Holm by hand for p = [0.02, 0.01, 0.2]. What does
the class-stratified bootstrap remove, and why does that make intervals narrower?

---------------------------------------------------------------------------------------------------------------------
## Part 4 — The original study, end to end
1. Question: do clean accuracy *rankings* survive corruption? Hypotheses fixed before results: H1 (orderings hold —
   primary), H2 (more ordering changes at high severity), H3 (the clean-best model loses the smallest share).
2. Data: fixed subset (seed 0, 10 per class) → official ImageNet-C files + matched clean → 31 conditions.
3. Inference: four frozen models, FP16 (chosen by rule A10 after a pilot), 1.24 M predictions with SHA-256 manifest.
4. Analysis: paired bootstrap (B = 2,000, seed 1), Holm, rules A1–A16 frozen 2026-11-19.
5. Results: H1 contradicted (3 significant reversals of 36: under contrast Swin-T and ConvNeXt-T overtake ViT-B/16;
   under Gaussian noise Swin-T overtakes ConvNeXt-T); H2 supported (2.0 vs 4.5 sign changes); H3 contradicted.
6. Reproduction: `bash run_all.sh` recomputes everything from the predictions in ~6 s. Re-verified on 2026-11-30.

---------------------------------------------------------------------------------------------------------------------
## Part 5 — Calibration (`src/extension/metrics.py`)
A model is **calibrated** if, among images where it says "80% sure", it is right about 80% of the time. Robust models
should also become *less confident* as images get worse; models are often over-confident under shift (Ovadia et al.,
NeurIPS 2019).
- **ECE** (expected calibration error; Guo et al., ICML 2017): split predictions into 15 equal-width bins of top-1
  confidence; ECE = Σ_b (n_b / N) · |accuracy_b − mean confidence_b|. 0 = perfect. Caveat: depends on the binning.
- **NLL** = mean −log p(true class): punishes confident mistakes heavily.
- **Brier score** = mean Σ_k (p_k − 1[k = y])². Since only one class is true, this equals 1 − 2·p_y + Σ_k p_k², so it
  can be stored with **two numbers per image** (p_y and Σ p_k²) instead of 1,000 probabilities — that is why prediction
  schema v2 stores `p_true` and `sum_p_sq` (`src/extension/evaluate.py`). The identity is checked in a test against
  the full softmax.
- The original v1 predictions store only the argmax, so calibration needs the new evaluator (one more reason Group A is
  re-evaluated).

---------------------------------------------------------------------------------------------------------------------
## Part 6 — Training: transfer learning and fine-tuning (`src/extension/train.py`)

### 6.1 Transfer learning and fine-tuning
*Transfer learning* reuses features learned on one task for another. *Fine-tuning* continues training a pretrained
network on new data, usually with a small learning rate so the useful features are adjusted, not destroyed. Here the
task and label set stay the same (ImageNet-1K); only the training *augmentation* changes, so the 1000-class head is kept
and **all** parameters are trained (`build_model` calls `requires_grad_(True)`). The original loader `load_model` is
unchanged and still returns a frozen model — a test checks both.

### 6.2 Frozen vs trainable parameters
`requires_grad=False` means autograd does not compute a gradient for that tensor, so the optimiser never changes it.
Freezing everything (baseline) = pure evaluation. Freezing early layers and training the head = "linear probing".
Training everything = full fine-tuning (this extension).

### 6.3 Cross-entropy and backpropagation
Loss for one image with true class y: L = −log p_y = −z_y + log Σ_j exp(z_j). Its gradient w.r.t. the logits is
p − onehot(y): push up the true class, push down the others in proportion to their probability. **Backpropagation**
applies the chain rule layer by layer from the loss back to every weight; PyTorch's autograd does this in
`loss.backward()`.

### 6.4 `model.train()` vs `model.eval()`
- `train()`: BatchNorm uses the current batch's statistics and updates its running averages; dropout (none in ResNet)
  would be active.
- `eval()`: BatchNorm uses the stored running averages, so predictions are deterministic and do not depend on what else
  is in the batch. Evaluation code always calls `eval()` (`evaluate_dev`, `predict_v2`).
Forgetting `eval()` at test time is a classic bug: accuracy depends on batch composition.

### 6.5 Optimiser and learning-rate schedule
- **SGD with momentum 0.9:** v ← 0.9·v + g; w ← w − lr·v (plus weight decay 1e-4·w, an L2 penalty that keeps weights
  small). Momentum smooths noisy mini-batch gradients.
- **Cosine schedule:** lr(t) = lr0 · ½(1 + cos(π t / T)) over all T steps — large steps early, tiny steps at the end.
  Stepped every batch (`scheduler.step()` in `train_one_epoch`).
- **Learning-rate choice:** fixed in advance as a pilot on the *dev split*: 3 candidate LRs, 2 epochs, Group B only, pick
  the best dev top-1, then use it for every group and seed. Choosing per group would give groups different tuning effort.

### 6.6 Mixed precision (AMP)
On a GPU, `torch.autocast(float16)` runs matrix multiplies in FP16 (about 2x faster on a T4, half the memory) while
keeping sensitive operations in FP32. Small FP16 gradients can underflow to 0, so `GradScaler` multiplies the loss by a
large factor before `backward()` and divides the gradients back before the optimiser step, skipping steps with
inf/NaN. On CPU the code uses plain FP32 (`autocast()` returns a no-op).

### 6.7 Checkpointing and resumption
Colab sessions end without warning. After every epoch the code saves model, optimiser (momentum buffers), scheduler,
scaler, epoch and history to `last.pt` (written to a temporary file and renamed, so a crash never leaves half a file).
On restart it restores all of them and continues. Because every augmented sample depends only on (seed, epoch, index)
and the shuffle order only on (seed, epoch), a resumed CPU run ends with **the same weights** as an uninterrupted one —
a test proves it by crashing a run on purpose. A finished run is never overwritten; a run folder whose settings differ
is refused (settings fingerprint).

### 6.8 Data augmentation
Random transformations of training images that keep the label: the model sees more variety and learns invariances.
- **Standard** (Group B): RandomResizedCrop(224) — a random crop covering 8–100% of the area with a random aspect ratio,
  resized to 224 — plus horizontal flip. No colour jitter, on purpose (it would overlap the held-out brightness/contrast).
- **Corruption-aware** (Group C): with probability 0.5, add one of the *seen* corruptions at a random severity 1–5
  (`src/extension/augment.py:corrupt_training_image`, re-using `demo.py`'s re-implementations of ImageNet-C).
- **AugMix** (Group D) — Part 8.

### 6.9 Data leakage
Leakage = information from the test set influencing training. Training on the 10,000 evaluation images, tuning the LR
on them, or picking the best epoch by them would all inflate results. Here: training images come from the ImageNet
**training** split; the dev split is carved from the training split too; the code checks file-name patterns, overlap
with every validation file name, and (on Colab) byte-identical copies (`src/extension/data.py:check_no_leakage`).
Near-duplicate photos across ImageNet splits are not detectable this way — a stated limitation.

**Self-test:** Why is early stopping turned off in the main protocol? (Different groups would get different numbers of
updates — unequal budgets.) What would happen if `evaluate_dev` forgot `model.eval()`? Why does GradScaler exist?

---------------------------------------------------------------------------------------------------------------------
## Part 7 — Generalisation to unseen corruptions (`documentation/generalization_protocol.md`)
- Training uses only **Gaussian noise and defocus blur** (seen).
- **Motion blur** = held-out *type* from a *seen family* (blur). A gain here shows transfer within the blur family.
- **Brightness, contrast, JPEG** = held-out *families* (no member used in training), under both the project's grouping
  and the ImageNet-C paper's grouping.
- The split was frozen in a file before any training and is read by both training and analysis.
- Caveats: blur-to-blur transfer is not "zero-shot"; noise may transfer to JPEG (both involve high frequencies);
  Mintun et al. (NeurIPS 2021) show that transfer follows augmentation–corruption similarity.

Why this matters: an intervention that only helps on the exact corruptions it trained on is "teaching to the test".
Real-world robustness needs transfer to distortions you did not anticipate.

---------------------------------------------------------------------------------------------------------------------
## Part 8 — AugMix from first principles (Hendrycks et al., ICLR 2020)

**Problem.** Training on one corruption (e.g. noise) tends to help on that corruption and transfer poorly to others,
and stacking many strong augmentations creates unrealistic images far from the data distribution.

**How a sample is built** (`src/extension/augment.py:augmix`, following the official code):
1. Make k = 3 *chains*. Each chain applies 1–3 randomly chosen operations from {autocontrast, equalize, posterize,
   rotate, solarize, shear x/y, translate x/y}. The official code leaves out contrast, brightness, colour and sharpness
   because they overlap ImageNet-C — the test corruptions should stay unseen.
2. Mix the chains with weights w ~ Dirichlet(1, 1, 1): x_mix = Σ_i w_i · chain_i(x). Mixing produces diverse images
   that are still "between" plausible augmentations.
3. Blend with the original: x_augmix = (1 − m)·x + m·x_mix with m ~ Beta(1, 1). This keeps the image close to the
   original — the "skip connection" of the augmentation.

**Loss.** Each training image gives three views: clean x, and two independent AugMix views x₁, x₂. With softmax outputs
p₀, p₁, p₂ and their mean M:
L = CE(p₀, y) + λ · JS(p₀, p₁, p₂),  JS = ⅓ [KL(p₀‖M) + KL(p₁‖M) + KL(p₂‖M)],  λ = 12.
Cross-entropy is computed on the clean view only. The Jensen–Shannon term forces the model to give *the same
prediction* for differently augmented views — it learns to be **consistent**, not just accurate on each view. A test
checks that the JS term is 0 when the three views give identical outputs (`test_augmix_loss_reduces_to_cross_entropy_when_views_agree`).

**How it differs from ordinary augmentation:** ordinary augmentation shows one random view per image and only asks for
the right label; AugMix shows several mixed views and also penalises disagreement between them.

**What this implementation actually is:** official operations, magnitudes, mixing and loss; but a short fine-tune with
a cosine schedule instead of 90–180 epochs from scratch. So it is "AugMix-style fine-tuning". It costs ~3x the
forward/backward work per step (three views), which is reported, not hidden. **No AugMix result exists yet.**

---------------------------------------------------------------------------------------------------------------------
## Part 9 — The extension's experiment design (`documentation/extension_methodology.md`)
- Groups: A frozen, B standard fine-tune (control), C corruption-aware fine-tune (treatment), D AugMix (optional).
- Why B exists: if C beats A, is it the corruptions or just more training? B answers that; the primary contrast is C − B.
- Same start checkpoint, data, epochs, batch size, optimiser and LR for B, C, D; seeds 0, 1, 2.
- Evaluation: once per final checkpoint on the original 31 conditions; Group A must reproduce the original predictions
  (≥ 99.9% agreement per condition) to prove the new evaluator matches the old pipeline.
- Statistics: families P (primary, C − B on clean/seen/held-out type/held-out families), S1 (B − A), S2 (C − A),
  S3 (D vs B and C), S4 (severity slopes); Holm inside each family. Decision rules E1–E5 written before any result.

**What actually happened (read the numbers in the report, Section 14):** E1 supported (+27.6 points on seen),
E2 "no meaningful clean cost" (−0.3, interval above −1), E3 supported (+4.0 on motion blur), E4 statistically
supported but not practically meaningful (+0.7 < 1 point), E5 supported. Notice how the 1-point threshold, fixed before
any result, is what stops "+0.7, p < 0.001" from being reported as a success.

**Self-test:** If C beats B by 3 points on seen corruptions but loses 1.5 points on clean images, what do E1 and E2
say? (E1 supported if Holm-significant; E2 "clean trade-off" if the clean loss is significant.)

---------------------------------------------------------------------------------------------------------------------
## Part 10 — Grad-CAM (`src/extension/gradcam.py`)
For class c and conv layer output A (K maps): α_k = mean over positions of ∂y_c/∂A_k; map = ReLU(Σ_k α_k A_k), upsampled
to the image. It highlights regions where increasing the activation would increase the class score. **Limits:** 7x7
resolution for ResNet-50; shows sensitivity, not cause; can look plausible even for a broken model (Adebayo et al.,
NeurIPS 2018). The project uses it only on examples chosen by a fixed rule (first images by subset order in each
category), never hand-picked, and does not apply it to transformers.

---------------------------------------------------------------------------------------------------------------------
## Part 11 — Reproducibility and engineering habits used here
- One YAML per experiment; settings fingerprinted per run; seeds explicit.
- Saved predictions + SHA-256 manifests are the reference, not re-runs.
- Every output file is written to a temporary name and renamed when complete.
- Tests use synthetic data with **planted answers**: e.g. a fake study where C is better only on seen corruptions must
  produce "E1 supported, E3/E4 not supported" (`tests/test_ext_analysis.py`).
- Status words: implemented / synthetic-tested / pilot-tested / executed / blocked — never "works" without evidence.

## Reading list (all cited in the report)
Hendrycks & Dietterich 2019 (ImageNet-C); Hendrycks et al. 2020 (AugMix); Hendrycks et al. 2021 (DeepAugment, "The Many
Faces of Robustness"); Mintun et al. 2021; He et al. 2016; Dosovitskiy et al. 2021; Liu et al. 2021 and 2022;
Efron & Tibshirani 1993; Holm 1979; Guo et al. 2017; Ovadia et al. 2019; Selvaraju et al. 2017; Adebayo et al. 2018.
