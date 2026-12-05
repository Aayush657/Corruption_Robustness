"""Training-time augmentation for the fine-tuning groups (extension_methodology.md §3, §5, §6).

Group B  standard:   RandomResizedCrop(224) + horizontal flip
Group C  corruption: B, then with probability p one SEEN corruption at a random severity
Group D  augmix:     B, then AugMix (returns three views: clean, augmix_1, augmix_2)

Every random choice made here uses the NumPy generator `rng` passed in, which the dataset seeds from
(seed, epoch, sample index). The crop and flip use torch's RNG, which the dataset seeds the same way.
These are TRAINING-time re-implementations; evaluation always uses the official ImageNet-C files.
"""
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps

from demo import CORRUPTIONS  # same re-implementations as the demo, with the official severity parameters
from src.models import IMAGENET_MEAN, IMAGENET_STD

IMAGE_SIZE = 224
normalize = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
crop_flip = T.Compose([T.RandomResizedCrop(IMAGE_SIZE), T.RandomHorizontalFlip()])
dev_transform = T.Compose([T.Resize(256), T.CenterCrop(IMAGE_SIZE), normalize])  # no randomness


# ---------------------------------------------------------------- Group C: seen corruptions
def corrupt_training_image(img, names, p, severities, rng):
    """With probability p, apply one corruption from `names` at a severity drawn from `severities`."""
    if rng.random() >= p:
        return img
    name = names[rng.integers(len(names))]
    severity = int(severities[rng.integers(len(severities))])
    x = np.asarray(img, dtype=np.float32) / 255
    y = np.clip(CORRUPTIONS[name](x, severity, rng), 0, 1)
    return Image.fromarray((y * 255).round().astype(np.uint8))


# ---------------------------------------------------------------- Group D: AugMix
# Operations and magnitudes follow google-research/augmix augmentations.py (read 2026-11-30).
# The official default list leaves out color, contrast, brightness and sharpness (they overlap ImageNet-C).
def _int_level(level, maxval):
    return int(level * maxval / 10)


def _float_level(level, maxval):
    return float(level) * maxval / 10


def _sample_level(severity, rng):
    return rng.uniform(0.1, severity)  # official sample_level: uniform in [0.1, severity]


def _sign(value, rng):
    return -value if rng.uniform() > 0.5 else value


def _affine(img, coeffs):
    return img.transform((IMAGE_SIZE, IMAGE_SIZE), Image.AFFINE, coeffs, resample=Image.BILINEAR)


AUGMIX_OPS = {
    "autocontrast": lambda img, s, rng: ImageOps.autocontrast(img),
    "equalize": lambda img, s, rng: ImageOps.equalize(img),
    "posterize": lambda img, s, rng: ImageOps.posterize(img, 4 - _int_level(_sample_level(s, rng), 4)),
    "rotate": lambda img, s, rng: img.rotate(_sign(_int_level(_sample_level(s, rng), 30), rng), resample=Image.BILINEAR),
    "solarize": lambda img, s, rng: ImageOps.solarize(img, 256 - _int_level(_sample_level(s, rng), 256)),
    "shear_x": lambda img, s, rng: _affine(img, (1, _sign(_float_level(_sample_level(s, rng), 0.3), rng), 0, 0, 1, 0)),
    "shear_y": lambda img, s, rng: _affine(img, (1, 0, 0, _sign(_float_level(_sample_level(s, rng), 0.3), rng), 1, 0)),
    "translate_x": lambda img, s, rng: _affine(img, (1, 0, _sign(_int_level(_sample_level(s, rng), IMAGE_SIZE / 3), rng), 0, 1, 0)),
    "translate_y": lambda img, s, rng: _affine(img, (1, 0, 0, 0, 1, _sign(_int_level(_sample_level(s, rng), IMAGE_SIZE / 3), rng))),
}


def augmix(img, rng, width=3, depth=-1, severity=1, alpha=1.0):
    """One AugMix view: mix `width` random chains of 1-3 operations with Dirichlet weights, then blend the mixture
    with the original image using a Beta-distributed weight m (official `aug` function in imagenet.py)."""
    ops = list(AUGMIX_OPS.values())
    ws = np.float32(rng.dirichlet([alpha] * width))
    m = np.float32(rng.beta(alpha, alpha))
    mix = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
    for i in range(width):
        chain = img.copy()
        for _ in range(depth if depth > 0 else int(rng.integers(1, 4))):
            chain = ops[rng.integers(len(ops))](chain, severity, rng)
        mix += ws[i] * normalize(chain)  # normalising before mixing is fine: the weights are convex
    return (1 - m) * normalize(img) + m * mix


# ---------------------------------------------------------------- one entry point per group
def make_train_transform(group, seen):
    """group: one entry of `groups` in the extension config, e.g. {"augment": "corruption", "p": 0.5, ...}.
    Returns f(pil_image, rng) -> tensor (or a tuple of 3 tensors for AugMix)."""
    kind = group["augment"]
    if kind not in ("standard", "corruption", "augmix"):
        raise ValueError(f"unknown augment kind {kind!r}")

    def transform(img, rng):
        img = crop_flip(img)
        if kind == "standard":
            return normalize(img)
        if kind == "corruption":
            return normalize(corrupt_training_image(img, seen, group["p"], group["severities"], rng))
        args = dict(width=group["width"], depth=group["depth"], severity=group["severity"], alpha=group["alpha"])
        return normalize(img), augmix(img, rng, **args), augmix(img, rng, **args)

    return transform
