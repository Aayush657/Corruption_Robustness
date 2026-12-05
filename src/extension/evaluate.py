"""Evaluate a checkpoint on the original 31 conditions (extension_methodology.md §7, §10). From the repository root:

  python -m src.extension.evaluate --config configs/extension/full_resnet50.yaml --run A
  python -m src.extension.evaluate --config configs/extension/full_resnet50.yaml --run experiments/resnet50/C_corruption_aware/seed_0

--run A = the frozen pretrained ResNet-50 (Group A), re-evaluated through this code so that every group shares one
evaluation path; its predictions are then checked against the original study's v1 predictions.

Output: <predictions_dir>/<run_id>/<condition>.csv.gz (schema v2), run_info.json, MANIFEST.sha256.
Schema v2 = the v1 columns (image_id, filename, wnid, true_label, model, corruption, severity, pred_label, correct)
followed by run_id, group, seed, confidence, p_true, sum_p_sq, top5_correct. The original v1 files are not touched.
Resumable: a condition whose file exists is skipped.
"""
import argparse
import gzip
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from src.common import ROOT, condition_name, list_conditions, path, prediction_file
from src.extension.config import load_ext_config
from src.extension.train import build_model, sha256_file
from src.inference import read_condition
from src.models import IMAGENET_MEAN, IMAGENET_STD, load_model, weight_file

SCHEMA_VERSION = 2


@torch.inference_mode()
def predict_v2(model, images_u8, labels, device, precision, batch_size):
    """Same preprocessing as src/inference.predict (uint8 -> [0,1] -> ImageNet mean/std, no resizing), but also keeps
    the confidence information needed for top-5, ECE, NLL and Brier without storing 1,000 probabilities per image."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    fp16 = precision == "fp16"
    assert not fp16 or device.type == "cuda", "FP16 is only used on a GPU"
    labels = torch.tensor(np.asarray(labels))  # a copy: pandas arrays can be read-only
    out = {k: [] for k in ("pred_label", "confidence", "p_true", "sum_p_sq", "top5_correct")}
    model.eval()
    for start in range(0, len(images_u8), batch_size):
        x = (images_u8[start:start + batch_size].to(device).float() / 255.0 - mean) / std
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            logits = model(x)
        p = logits.float().softmax(dim=1).cpu()          # probabilities in FP32
        y = labels[start:start + batch_size]
        top5 = p.topk(5, dim=1).indices
        out["pred_label"].append(p.argmax(dim=1))  # as src/inference.predict: an exact FP16 tie goes to the lower index
        out["confidence"].append(p.max(dim=1).values)
        out["p_true"].append(p.gather(1, y[:, None])[:, 0])
        out["sum_p_sq"].append((p * p).sum(dim=1))
        out["top5_correct"].append((top5 == y[:, None]).any(dim=1).int())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def load_run(ext, run, device):
    """Return (model, info) for "A" (frozen pretrained) or a finished training-run folder."""
    if run == "A" and not ext["model"]["weights"]:  # synthetic tests only: a fixed random network stands in for A
        torch.manual_seed(0)
        model = build_model(ext["model"])
        info = {"run_id": "A_pretrained", "group": "A_pretrained", "seed": -1, "checkpoint": "random init (synthetic)"}
    elif run == "A":
        model, weights = load_model(ext["model"]["arch"], ext["model"]["weights"])
        info = {"run_id": "A_pretrained", "group": "A_pretrained", "seed": -1, "checkpoint": weight_file(weights)}
    else:
        run_dir = ROOT / run
        meta = json.loads((run_dir / "metadata.json").read_text())
        assert meta["status"] == "finished", f"{run_dir} has not finished training"
        final = run_dir / "checkpoints" / "final.pt"
        assert sha256_file(final) == meta["final_checkpoint_sha256"], "final.pt differs from the one training wrote"
        model = build_model({"arch": ext["model"]["arch"], "weights": None})
        model.load_state_dict(torch.load(final, map_location="cpu", weights_only=True))
        info = {"run_id": meta["run_id"], "group": meta["group"], "seed": meta["seed"],
                "checkpoint": str(final.relative_to(ROOT)) if final.is_relative_to(ROOT) else str(final),
                "checkpoint_sha256": meta["final_checkpoint_sha256"], "config_hash": meta["config_hash"]}
    return model.to(device).eval(), info


def write_manifest(out_dir):
    """SHA-256 of the DECOMPRESSED bytes, listed under the .csv name: the format reproduce.check_manifest reads."""
    lines = [f"{hashlib.sha256(gzip.decompress(f.read_bytes())).hexdigest()}  {f.name[:-3]}"
             for f in sorted(out_dir.glob("*.csv.gz"))]
    (out_dir / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def evaluate_run(base, ext, run, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = ext["eval"]["precision"] if device.type == "cuda" else "fp32"
    model, info = load_run(ext, run, device)
    out_dir = ROOT / ext["out"]["predictions_dir"] / info["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    info.update(schema_version=SCHEMA_VERSION, precision=precision, device=str(device))
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    subset = pd.read_csv(path(base, "subset_csv"))
    cond_dir = path(base, "data_root") / "conditions"
    for corruption, severity in list_conditions(base):
        name = condition_name(corruption, severity)
        out = out_dir / f"{name}.csv.gz"
        if out.exists():
            continue
        t0 = time.time()
        images = read_condition(cond_dir / f"{name}.tar", subset)  # the original decoder, unchanged
        r = predict_v2(model, images, subset["label"].to_numpy(), device, precision, ext["eval"]["batch_size"])
        df = pd.DataFrame({
            "image_id": np.arange(len(subset)), "filename": subset["filename"], "wnid": subset["wnid"],
            "true_label": subset["label"], "model": info["run_id"], "corruption": corruption, "severity": severity,
            "pred_label": r["pred_label"], "correct": (r["pred_label"] == subset["label"].to_numpy()).astype(int),
            "run_id": info["run_id"], "group": info["group"], "seed": info["seed"],
            "confidence": r["confidence"].round(6), "p_true": r["p_true"].round(6), "sum_p_sq": r["sum_p_sq"].round(6),
            "top5_correct": r["top5_correct"]})
        tmp = out.with_name(out.name + ".tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(out)  # appears only when complete
        print(f"{info['run_id']} {name}: {time.time() - t0:.0f}s accuracy {df['correct'].mean():.4f}", flush=True)
    write_manifest(out_dir)
    return out_dir


def agreement_with_original(base, ext, a_dir, model_name="resnet50"):
    """Section 10 check: Group A through the new evaluator vs the original v1 predictions, per condition."""
    rows = []
    for corruption, severity in list_conditions(base):
        name = f"{condition_name(corruption, severity)}.csv"
        old = pd.read_csv(prediction_file(path(base, "predictions_dir"), name))
        old = old[old["model"] == model_name].set_index("filename")["pred_label"]
        new = pd.read_csv(prediction_file(a_dir, name)).set_index("filename")["pred_label"]
        rows.append({"condition": name[:-4], "agreement": float((old.loc[new.index] == new).mean())})
    table = pd.DataFrame(rows)
    table.to_csv(a_dir / "agreement_with_original.csv", index=False)
    ok = table["agreement"].min() >= ext["eval"]["min_agreement_with_original"]
    return table, bool(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True, help='"A" or a training-run folder')
    args = parser.parse_args()
    base, ext = load_ext_config(args.config)
    out_dir = evaluate_run(base, ext, args.run)
    if args.run == "A":
        table, ok = agreement_with_original(base, ext, out_dir)
        print(table.describe().loc[["min", "mean"]])
        if not ok:
            raise SystemExit("Group A disagrees with the original predictions: the evaluator is wrong; stop here")
        print("Group A matches the original predictions (agreement >= threshold in every condition)")


if __name__ == "__main__":
    main()
