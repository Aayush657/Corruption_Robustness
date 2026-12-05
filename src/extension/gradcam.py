"""Grad-CAM for ResNet-50 (Selvaraju et al., ICCV 2017) and the failure-example figure. From the repository root
(needs the condition tars and finished runs, i.e. Colab):

  python -m src.extension.gradcam --config configs/extension/full_resnet50.yaml

Grad-CAM for class c at a convolutional layer: weight each feature map A_k by the average gradient of the class score
y_c over that map (alpha_k = mean_ij dy_c/dA_k[i,j]), sum, keep the positive part: cam = ReLU(sum_k alpha_k A_k).
We use ResNet-50's last block (layer4, 7x7 maps for a 224 input), upsampled to 224x224 and scaled to [0, 1].

Limitations (stated in the report): Grad-CAM is coarse (7x7), shows where the class score is SENSITIVE, not why the
model decided; it is not a causal explanation and saliency methods can fail sanity checks (Adebayo et al., 2018).
It is used only to look at a few examples chosen by a fixed rule (analysis.py: failure_examples.csv).
"""
import argparse
import io
import tarfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.common import ROOT, condition_name, path
from src.models import IMAGENET_MEAN, IMAGENET_STD


def grad_cam(model, layer, x, class_idx):
    """x: (N, 3, H, W) normalised images; class_idx: (N,) classes to explain. Returns (N, H, W) maps in [0, 1]."""
    store = {}
    hook = layer.register_forward_hook(lambda module, inp, out: store.update(act=out))
    model.eval()
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)  # makes the graph exist even if the weights are frozen
        logits = model(x)
        act = store["act"]
        score = logits.gather(1, torch.as_tensor(class_idx).view(-1, 1)).sum()
        grads, = torch.autograd.grad(score, act)
    hook.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)            # alpha_k
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))     # (N, 1, h, w)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    peak = cam.flatten(1).max(dim=1).values.clamp_min(1e-12)
    return (cam / peak[:, None, None]).detach()


def to_tensor(u8):
    x = torch.from_numpy(np.asarray(u8, dtype=np.float32) / 255).permute(2, 0, 1)
    return ((x - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None])[None]


def read_image(tar_path, key):
    with tarfile.open(tar_path) as tar:
        return np.asarray(Image.open(io.BytesIO(tar.extractfile(key).read())).convert("RGB"))


def failure_figure(base, ext, out_file, per_kind=2):
    """Rows: the first `per_kind` examples of each kind in failure_examples.csv. Columns: clean, corrupted, and Grad-CAM
    of A, of B seed 0 and of C seed 0 for their own predicted class on the corrupted image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torchvision
    from src.extension.evaluate import load_run

    examples = pd.read_csv(ROOT / ext["out"]["results_dir"] / "failure_examples.csv")
    examples = examples.groupby("kind", sort=False).head(per_kind)
    categories = torchvision.models.ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    exp = ROOT / ext["out"]["experiments_dir"] / ext["model"]["arch"]
    runs = {"A": "A", "B s0": str(exp / "B_standard" / "seed_0"), "C s0": str(exp / "C_corruption_aware" / "seed_0")}
    models = {k: load_run(ext, v, torch.device("cpu")) for k, v in runs.items()}
    cond_dir = path(base, "data_root") / "conditions"
    fig, axes = plt.subplots(len(examples), 5, figsize=(12, 2.6 * len(examples)), squeeze=False)
    for r, ex in enumerate(examples.itertuples()):
        key = f"{ex.wnid}/{ex.filename}"
        clean = read_image(cond_dir / "clean_0.tar", key)
        corrupted = read_image(cond_dir / f"{condition_name(ex.corruption, ex.severity)}.tar", key)
        axes[r, 0].imshow(clean)
        axes[r, 0].set_title(f"{ex.kind}\ntrue: {categories[ex.true_label][:22]}", fontsize=8)
        axes[r, 1].imshow(corrupted)
        axes[r, 1].set_title(f"{ex.corruption} s{ex.severity}", fontsize=8)
        for c, (name, (model, info)) in enumerate(models.items(), start=2):
            pred = getattr(ex, f"pred_{info['run_id']}")
            cam = grad_cam(model, model.layer4, to_tensor(corrupted), [pred])[0].numpy()
            axes[r, c].imshow(corrupted)
            axes[r, c].imshow(cam, cmap="jet", alpha=0.45)
            conf = getattr(ex, f"conf_{info['run_id']}")
            axes[r, c].set_title(f"{name}: {categories[pred][:18]} ({conf:.0%})", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Examples chosen by a fixed rule (first by subset order, severity 3). Grad-CAM shows sensitivity, "
                 "not causes.", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    from src.extension.config import load_ext_config
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/extension/full_resnet50.yaml")
    args = parser.parse_args()
    base, ext = load_ext_config(args.config)
    out = ROOT / ext["out"]["results_dir"] / "graphs" / "failure_examples_gradcam.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    failure_figure(base, ext, out)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
