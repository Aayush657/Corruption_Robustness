# Generalisation protocol — corruption holdout split (FROZEN 2026-11-30, before any training)

The split below is fixed before any model is fine-tuned and before any extension result exists. It is stored in
code as `configs/extension/holdout_split.yaml` and read by both training and analysis, so the two can never
disagree. **It will not be changed after results are seen.** A different split may only be added later as a
separately named, exploratory protocol.

## 1. The six evaluation corruptions and their families
Two family groupings exist, and the split is chosen so the claims hold under **both**:

| Corruption | Family in this project (`config.yaml`) | Family in the ImageNet-C paper |
|---|---|---|
| Gaussian noise | noise | noise |
| Defocus blur | blur | blur |
| Motion blur | blur | blur |
| Brightness | photometric | weather |
| Contrast | photometric | digital |
| JPEG compression | compression | digital |

## 2. The split
| Role | Corruptions | Claim it supports |
|---|---|---|
| **Seen** (used in Group C training) | Gaussian noise, defocus blur | improvement on corruptions the model trained on (RQ2) |
| **Held-out type, seen family** | motion blur | generalisation to an *unseen corruption type* whose family (blur) was seen (RQ4a) |
| **Held-out families** | brightness, contrast, JPEG compression | generalisation to *unseen corruption families* (RQ4b): no corruption from these families, under either grouping, is used in training |

Why this split and not the example in the brief (noise + defocus + brightness seen):
- With brightness seen, contrast would share its "photometric" family, so only JPEG would be a held-out family under
  the project grouping, and under the paper grouping brightness (weather) and contrast/JPEG (digital) would be split
  awkwardly. Training on noise + defocus only gives **three** held-out-family corruptions under both groupings and
  keeps one clean "same family, new type" test (motion blur).
- Two seen corruptions keep each corrupted training sample's distribution simple (one noise, one blur).

## 3. What is and is not "unseen"
- Motion blur is **not** a fully unseen distortion: defocus blur is also a low-pass filter. A gain on motion blur
  shows transfer *within* the blur family, nothing more.
- "Held-out family" means no training image was corrupted by any member of that family. It does **not** mean the
  model never saw related statistics:
  - Group B and C use RandomResizedCrop, which rescales images (mild blur/aliasing), and the ImageNet training photos
    themselves vary in brightness, contrast and JPEG quality. These are present for B as well, so they cancel in the
    primary C − B contrast.
  - Gaussian noise is high-frequency; JPEG compression removes high frequencies and adds blocking. Some transfer from
    noise to JPEG would therefore not be surprising (Mintun et al., 2021, show transfer tracks augmentation–corruption
    similarity). Results on JPEG are reported per corruption as well as in the family mean.
- Group D (AugMix) uses no ImageNet-C corruption, but its operations autocontrast, equalize (contrast/brightness
  statistics) and posterize (colour quantisation) are related to the held-out families. D's held-out numbers are
  reported, but **not** described as zero-shot.

## 4. Severity in training vs evaluation
Group C samples severities 1–5 uniformly with the official ImageNet-C parameters (see `extension_methodology.md` §5).
So "seen" means *same corruption type and same parameter range, but a re-implementation and a different image*, not the
same test files. Evaluation always uses the official ImageNet-C JPEGs of the fixed 10,000-image subset.

## 5. Reporting
Every extension table reports **clean**, **seen**, **held-out type** and **held-out families** separately, plus each
of the six corruptions. A single averaged "robustness" number is never reported on its own.
