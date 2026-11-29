"""Live demo, NOT part of the experiment: the four models' top-1 guesses on any photo, clean and under the six
corruptions. The corruptions below are simple re-implementations of the ImageNet-C recipes for this demo only;
every number in the report comes from the official ImageNet-C files (predictions/), never from this script.

    python demo.py path/to/photo.jpg [--severity 1-5]

Writes demo_output.png (current folder, or --out) and prints a table. CPU only, FP32, ~10-30 s.
The four weight files are downloaded on the first run (about 650 MB), exactly as in the main pipeline.
"""
import argparse
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.common import load_config
from src.models import IMAGENET_MEAN, IMAGENET_STD, load_models

NAMES = {"resnet50": "ResNet-50", "vit_b_16": "ViT-B/16", "swin_t": "Swin-T", "convnext_tiny": "ConvNeXt-T",
         "ensemble": "Average of 4"}


def prepare(photo):
    """Resize the short side to 256 and center-crop 224, as ImageNet-C does before corrupting."""
    img = Image.open(photo).convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = img.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return np.asarray(img.crop((left, top, left + 224, top + 224)), dtype=np.float32) / 255


def _blur(x, kernel):
    """Convolve each colour channel of an HxWx3 image in [0,1] with a 2-D kernel (reflect padding)."""
    k = torch.tensor(kernel / kernel.sum(), dtype=torch.float32)[None, None].repeat(3, 1, 1, 1)
    t = torch.from_numpy(x).permute(2, 0, 1)[None]
    t = F.pad(t, (k.shape[3] // 2,) * 2 + (k.shape[2] // 2,) * 2, mode="reflect")
    return F.conv2d(t, k, groups=3)[0].permute(1, 2, 0).numpy()


def _jpeg(x, quality):
    buf = io.BytesIO()
    Image.fromarray((x * 255).round().astype(np.uint8)).save(buf, "JPEG", quality=quality)
    return np.asarray(Image.open(buf), dtype=np.float32) / 255


def _brightness(x, c):
    hsv = np.asarray(Image.fromarray((x * 255).round().astype(np.uint8)).convert("HSV"), dtype=np.float32)
    hsv[..., 2] = np.clip(hsv[..., 2] + c * 255, 0, 255)
    return np.asarray(Image.fromarray(hsv.round().astype(np.uint8), "HSV").convert("RGB"), dtype=np.float32) / 255


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.float32)


def _line(n):
    return np.ones((1, n), dtype=np.float32)  # horizontal motion


# Severity parameters follow the ImageNet-C recipes (Hendrycks & Dietterich, 2019); the blurs are simplified.
CORRUPTIONS = {
    "gaussian_noise": lambda x, s, rng: x + rng.normal(0, [.08, .12, .18, .26, .38][s - 1], x.shape),
    "defocus_blur": lambda x, s, rng: _blur(x, _disk([3, 4, 6, 8, 10][s - 1])),
    "motion_blur": lambda x, s, rng: _blur(x, _line([7, 11, 17, 25, 31][s - 1])),
    "brightness": lambda x, s, rng: _brightness(x, [.1, .2, .3, .4, .5][s - 1]),
    "contrast": lambda x, s, rng: (x - x.mean()) * [.4, .3, .2, .1, .05][s - 1] + x.mean(),
    "jpeg_compression": lambda x, s, rng: _jpeg(x, [25, 18, 15, 10, 7][s - 1]),
}


def corrupt(x, name, severity, seed=0):
    return np.clip(CORRUPTIONS[name](x, severity, np.random.default_rng(seed)), 0, 1).astype(np.float32)


@torch.no_grad()
def probabilities(models, images):
    """images: list of HxWx3 arrays in [0,1]. Returns {model: N x 1000 softmax probabilities}, plus "ensemble":
    the average of the four (a demo-only extra; the experiment evaluates each model on its own)."""
    t = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    t = (t - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None]
    probs = {name: model(t).softmax(1) for name, (model, _) in models.items()}
    probs["ensemble"] = torch.stack(list(probs.values())).mean(0)
    return probs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("photo")
    ap.add_argument("--severity", type=int, default=3, choices=range(1, 6))
    ap.add_argument("--out", default="demo_output.png")
    a = ap.parse_args()

    clean = prepare(a.photo)
    titles = ["clean"] + [f"{c.replace('_', ' ')} ({a.severity})" for c in CORRUPTIONS]
    images = [clean] + [corrupt(clean, c, a.severity) for c in CORRUPTIONS]
    models = load_models(load_config(), "cpu")
    categories = next(iter(models.values()))[1].meta["categories"]
    probs = probabilities(models, images)
    preds = {m: [(categories[j], float(q)) for q, j in zip(*p.max(1))] for m, p in probs.items()}

    print(f"{'condition':<22}" + "".join(f"{NAMES[m]:<27}" for m in preds))
    for k, title in enumerate(titles):
        print(f"{title:<22}" + "".join(f"{p[k][0][:19]:<19} {p[k][1]:4.0%}   " for p in preds.values()))
    print("\nTop 3 on the clean image (similar classes share the probability, so the top-1 % looks low):")
    for m, p in probs.items():
        q, j = p[0].topk(3)
        print(f"  {NAMES[m]:<14}" + ",  ".join(f"{categories[i]} {v:.0%}" for i, v in zip(j, q)))

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(images), figsize=(3.1 * len(images), 3.1))
    for k, (ax, img, title) in enumerate(zip(axes, images, titles)):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        lines = []
        for m, p in preds.items():
            changed = " *" if k and p[k][0] != p[0][0] else ""
            lines.append(f"{NAMES[m]}: {p[k][0][:18]} {p[k][1]:.0%}{changed}")
        ax.text(0, -0.04, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=7.5, family="monospace")
    fig.suptitle(f"Demo on {Path(a.photo).name}: top-1 guess per model (* = differs from that model's clean "
                 "guess). Approximate corruptions; not experiment results.", fontsize=9, y=1.02)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {a.out}")


if __name__ == "__main__":
    main()
