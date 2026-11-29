"""Run the frozen models and save per-image predictions (phases 2-3). Run from the repository root:

  python -m src.inference pilot     # 1,000 images: throughput, FP16-vs-FP32 agreement, official-transform check
  python -m src.inference run       # all 31 conditions -> predictions/<condition>.csv (+ SHA-256 manifest)
  python -m src.inference official  # reference only: clean accuracy with each model's own torchvision transform

`run` is resumable: a condition whose CSV already exists is skipped, so an interrupted Colab
session only repeats the condition it was working on.
"""
import argparse
import hashlib
import io
import json
import tarfile
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.common import condition_name, list_conditions, load_config, path
from src.models import IMAGENET_MEAN, IMAGENET_STD, load_models


def read_condition(tar_path, subset):
    """Decode the stored 224x224 JPEGs of one condition, in subset order.
    Returns a uint8 tensor (N, 3, 224, 224). Each JPEG is decoded once and shared by all models."""
    with tarfile.open(tar_path) as tar:
        data = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    images = np.empty((len(subset), 224, 224, 3), dtype=np.uint8)
    for i, key in enumerate(subset["wnid"] + "/" + subset["filename"]):
        img = Image.open(io.BytesIO(data[key])).convert("RGB")
        assert img.size == (224, 224), f"{tar_path.name}:{key} is {img.size}; no resizing is allowed"
        images[i] = np.asarray(img)
    return torch.from_numpy(images).permute(0, 3, 1, 2)


@torch.inference_mode()  # no gradients are ever computed
def predict(model, images_u8, device, precision, batch_size):
    """Top-1 class over all 1,000 classes. Shared preprocessing for every model:
    uint8 -> [0, 1] -> normalise with the ImageNet mean/std. No resizing."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    use_fp16 = precision == "fp16"
    assert not use_fp16 or device.type == "cuda", "FP16 is only used on a GPU"
    preds = []
    for start in range(0, len(images_u8), batch_size):  # same batch order for every model
        x = images_u8[start:start + batch_size].to(device).float() / 255.0
        x = (x - mean) / std
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            logits = model(x)
        preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def sha256(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def run_all(cfg, subset, models, device):
    pred_dir = path(cfg, "predictions_dir")
    pred_dir.mkdir(parents=True, exist_ok=True)
    cond_dir = path(cfg, "data_root") / "conditions"
    inf = cfg["inference"]
    for corruption, severity in list_conditions(cfg):
        name = condition_name(corruption, severity)
        out = pred_dir / f"{name}.csv"
        if out.exists():
            print(f"{name}: done earlier, skipping")
            continue
        t0 = time.time()
        images = read_condition(cond_dir / f"{name}.tar", subset)
        frames = []
        for model_name, (model, _) in models.items():
            pred = predict(model, images, device, inf["precision"], inf["batch_size"])
            frames.append(pd.DataFrame({
                "image_id": np.arange(len(subset)), "filename": subset["filename"], "wnid": subset["wnid"],
                "true_label": subset["label"], "model": model_name, "corruption": corruption,
                "severity": severity, "pred_label": pred, "correct": (pred == subset["label"].to_numpy()).astype(int),
            }))
        df = pd.concat(frames)
        tmp = out.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False)
        tmp.rename(out)  # appears only when complete, so a half-written file is never mistaken for done
        acc = df.groupby("model")["correct"].mean().round(4).to_dict()
        print(f"{name}: {time.time() - t0:.0f}s  accuracy {acc}")
    write_manifest(pred_dir)


def write_manifest(pred_dir):
    """SHA-256 of every prediction file, in `sha256sum -c` format."""
    lines = [f"{sha256(f)}  {f.name}" for f in sorted(pred_dir.glob("*.csv"))]
    (pred_dir / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    print(f"manifest: {len(lines)} files")


def official_transform_predictions(models, source_tar, device, keys):
    """Each model's own torchvision evaluation transform on the ORIGINAL validation JPEGs (FP32).
    Reference value only (D1 §8); never mixed into the paired comparison."""
    with tarfile.open(source_tar) as tar:
        data = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    out = {}
    with torch.inference_mode():
        for model_name, (model, weights) in models.items():
            transform = weights.transforms()  # e.g. Swin-T: resize 232 bicubic, crop 224
            preds = []
            for start in range(0, len(keys), 64):
                batch = torch.stack([transform(Image.open(io.BytesIO(data[k])).convert("RGB"))
                                     for k in keys[start:start + 64]])
                preds.append(model(batch.to(device)).argmax(1).cpu())
            out[model_name] = torch.cat(preds).numpy()
    return out


def pilot(cfg, subset, models, device):
    """D1 §15 phase 2: timing, FP16 check and official-transform check on 1,000 images
    (the first subset image of every class)."""
    pilot_rows = subset.groupby("wnid", sort=True).head(1).reset_index(drop=True)
    assert len(pilot_rows) == cfg["inference"]["pilot_images"]
    images = read_condition(path(cfg, "data_root") / "conditions" / "clean_0.tar", pilot_rows)
    labels = pilot_rows["label"].to_numpy()
    bs = cfg["inference"]["batch_size"]
    report = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch": torch.__version__, "models": {}}
    keys = list(pilot_rows["wnid"] + "/" + pilot_rows["filename"])
    official = official_transform_predictions(models, path(cfg, "data_root") / "clean_source.tar", device, keys)
    for name, (model, _) in models.items():
        predict(model, images[:bs], device, "fp32", bs)  # warm-up, not timed
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        p32 = predict(model, images, device, "fp32", bs)
        fp32_speed = len(images) / (time.time() - t0)
        entry = {"fp32_images_per_s": round(fp32_speed, 1),
                 "matched_clean_acc_fp32": float((p32 == labels).mean()),
                 "official_transform_acc": float((official[name] == labels).mean())}
        if device.type == "cuda":
            t0 = time.time()
            p16 = predict(model, images, device, "fp16", bs)
            entry["fp16_images_per_s"] = round(len(images) / (time.time() - t0), 1)
            entry["fp16_fp32_agreement"] = float((p16 == p32).mean())
        report["models"][name] = entry
        print(name, entry)
    agreements = [m.get("fp16_fp32_agreement", 0.0) for m in report["models"].values()]
    # Pre-stated rule: FP16 only if EVERY model agrees >= 99.9%, so all models share one precision.
    report["recommended_precision"] = "fp16" if min(agreements) >= cfg["inference"]["fp16_min_agreement"] else "fp32"
    out = path(cfg, "results_dir") / "pilot_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"pilot report -> {out}")


def official(cfg, subset, models, device):
    keys = list(subset["wnid"] + "/" + subset["filename"])
    preds = official_transform_predictions(models, path(cfg, "data_root") / "clean_source.tar", device, keys)
    rows = [pd.DataFrame({"image_id": np.arange(len(subset)), "filename": subset["filename"],
                          "true_label": subset["label"], "model": m, "pred_label": p,
                          "correct": (p == subset["label"].to_numpy()).astype(int)})
            for m, p in preds.items()]
    pred_dir = path(cfg, "predictions_dir")
    pd.concat(rows).to_csv(pred_dir / "official_transform_clean.csv", index=False)
    write_manifest(pred_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["pilot", "run", "official"])
    args = parser.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # CPU fallback works, just slowly
    subset = pd.read_csv(path(cfg, "subset_csv"))
    models = load_models(cfg, device)
    {"pilot": pilot, "run": run_all, "official": official}[args.step](cfg, subset, models, device)


if __name__ == "__main__":
    main()
