"""Fine-tune one group with one seed (extension_methodology.md §3, §9). Run from the repository root:

  python -m src.extension.train --config configs/extension/full_resnet50.yaml --group C_corruption_aware --seed 0

Output: <experiments_dir>/<arch>/<group>/seed_<seed>/
  config.yaml      the exact settings of this run (+ fingerprint)
  metrics.csv      one row per epoch: train loss, dev loss / top-1 / top-5, learning rate, times
  log.txt          everything printed
  metadata.json    run id, git commit, data, hardware, software, status, timings, final checkpoint SHA-256
  checkpoints/last.pt   full state after every epoch (resume)      checkpoints/final.pt   weights only (evaluation)

Resumable: after an interruption the same command continues from the last finished epoch. A finished run is never
overwritten, and a run folder whose settings differ from the current config is refused.
"""
import argparse
import contextlib
import hashlib
import json
import platform
import random
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
import yaml
from torch.utils.data import DataLoader

from src.common import ROOT, path
from src.extension.augment import dev_transform, make_train_transform
from src.extension.config import config_hash, load_ext_config
from src.extension.data import TarImages, check_no_leakage
from src.models import load_model, weight_file


def build_model(model_cfg):
    """The pretrained torchvision checkpoint (same loader as the original study), made trainable again.
    weights: null gives a randomly initialised network (synthetic tests only)."""
    if model_cfg["weights"]:
        model, weights = load_model(model_cfg["arch"], model_cfg["weights"])  # same loader as the original study
        model.weight_file = weight_file(weights)  # e.g. resnet50-0676ba61.pth, recorded in metadata.json
    else:
        model = getattr(torchvision.models, model_cfg["arch"])(weights=None)
        model.weight_file = None
    return model.requires_grad_(True)  # full fine-tuning: every parameter is trained


def augmix_loss(logits, targets, weight):
    """Official AugMix loss: cross-entropy on the clean view only + weight x Jensen-Shannon divergence between the
    softmax outputs of (clean, augmix_1, augmix_2). JS = mean of KL(p_i || M), M = mean of the three p_i."""
    clean, aug1, aug2 = logits.float().chunk(3)
    loss = F.cross_entropy(clean, targets)
    p = [F.softmax(z, dim=1) for z in (clean, aug1, aug2)]
    log_m = torch.clamp((p[0] + p[1] + p[2]) / 3, 1e-7, 1).log()
    return loss + weight * sum(F.kl_div(log_m, q, reduction="batchmean") for q in p) / 3


def autocast(device, amp):
    """FP16 mixed precision on CUDA only; plain FP32 on CPU."""
    return torch.autocast("cuda", dtype=torch.float16) if amp and device.type == "cuda" else contextlib.nullcontext()


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, amp, jsd_weight, max_steps, accum_steps=1):
    """accum_steps > 1: the batch goes through the model in that many equal parts and their gradients are summed
    before the one optimiser step (Group D on a 16 GB T4: 3 x 128 AugMix views do not fit in memory at once)."""
    model.train()  # BatchNorm uses batch statistics and updates its running averages
    total, n = 0.0, 0
    for step, (x, y) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        views = list(x) if isinstance(x, (list, tuple)) else [x]  # AugMix: (clean, augmix_1, augmix_2)
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for part, y_part in enumerate(y.chunk(accum_steps)):
            x_part = torch.cat([v.chunk(accum_steps)[part] for v in views]).to(device)  # views stacked, as before
            y_part = y_part.to(device)
            with autocast(device, amp):
                logits = model(x_part)
            loss = augmix_loss(logits, y_part, jsd_weight) if jsd_weight else F.cross_entropy(logits.float(), y_part)
            loss = loss * len(y_part) / len(y)  # parts weighted by size: the sum is the whole-batch mean loss
            scaler.scale(loss).backward()  # the scaler multiplies the loss so FP16 gradients do not underflow
            batch_loss += loss.item()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()  # cosine schedule is stepped every batch
        total += batch_loss * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def evaluate_dev(model, loader, device, amp, max_batches=None):
    """Clean dev split (ImageNet TRAIN images held out from training): loss, top-1, top-5."""
    model.eval()
    loss, top1, top5, n = 0.0, 0, 0, 0
    for b, (x, y) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with autocast(device, amp):
            logits = model(x).float()
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        best5 = logits.topk(5, dim=1).indices
        top1 += (best5[:, 0] == y).sum().item()
        top5 += (best5 == y[:, None]).any(dim=1).sum().item()
        n += len(y)
    return loss / n, top1 / n, top5 / n


def environment():
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):  # no git, or too slow (git status on a Drive mount)
            return "unknown"
    cuda = torch.cuda.is_available()
    status = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": "unknown" if status == "unknown" else bool(status),
            "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0) if cuda else "cpu",
            "cpu": platform.processor(), "platform": platform.platform()}


def sha256_file(file):
    h = hashlib.sha256()
    with open(file, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def run(base, ext, group_name, seed, lr=None, device=None):
    """Train one (group, seed) run, resuming if possible. Returns the run folder."""
    train_cfg = dict(ext["train"], **({"lr": lr} if lr else {}))
    group = ext["groups"][group_name]
    settings = {"model": ext["model"], "train": train_cfg, "group": {group_name: group}, "seed": seed,
                "data": ext["data"], "seen_corruptions": ext["split"]["seen"]}
    fingerprint = config_hash(settings)
    run_id = f"{group_name}_s{seed}" + (f"_lr{lr:g}" if lr else "")
    run_dir = ROOT / ext["out"]["experiments_dir"] / ext["model"]["arch"] / group_name / (
        f"seed_{seed}" + (f"_lr{lr:g}" if lr else ""))
    meta_file, ckpt_dir = run_dir / "metadata.json", run_dir / "checkpoints"
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta["config_hash"] != fingerprint:
            raise RuntimeError(f"{run_dir} was made with different settings; use a new experiments_dir")
        if meta["status"] == "finished":
            print(f"{run_id}: already finished, not overwritten")
            return run_dir
        started = meta["started"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    (run_dir / "config.yaml").write_text(yaml.safe_dump({"run_id": run_id, "config_hash": fingerprint, **settings}))
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # --- data: ImageNet TRAIN split only, leakage checked before anything is trained
    table = pd.read_csv(ROOT / ext["data"]["train_csv"])
    check_no_leakage(table, path(base, "val_labels_csv"), path(base, "subset_csv"))
    tar = path(base, "data_root") / ext["data"]["train_tar"]
    train_set = TarImages(tar, table[table["split"] == "train"], make_train_transform(group, ext["split"]["seen"]), seed)
    dev_set = TarImages(tar, table[table["split"] == "dev"], lambda img, rng: dev_transform(img), seed)
    bs, workers = train_cfg["batch_size"], train_cfg["num_workers"]
    dev_loader = DataLoader(dev_set, batch_size=bs, shuffle=False, num_workers=workers)

    model = build_model(ext["model"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=train_cfg["lr"], momentum=train_cfg["momentum"],
                                weight_decay=train_cfg["weight_decay"])
    steps = len(train_set) // bs  # drop_last=True below
    if train_cfg["max_steps_per_epoch"]:
        steps = min(steps, train_cfg["max_steps_per_epoch"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps * train_cfg["epochs"]))
    amp = bool(train_cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, history = 0, []
    if (ckpt_dir / "last.pt").exists():  # resume: restore everything that changes during training
        state = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
        assert state["config_hash"] == fingerprint
        for obj, key in ((model, "model"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            obj.load_state_dict(state[key])
        start_epoch, history = state["epoch"], state["history"]
        log(f"{run_id}: resumed after epoch {start_epoch}")
    meta = {"run_id": run_id, "group": group_name, "seed": seed, "config_hash": fingerprint, "status": "running",
            "checkpoint_start": {**ext["model"], "weight_file": model.weight_file},
            "train_images": len(train_set), "dev_images": len(dev_set),
            "train_csv_sha256": sha256_file(ROOT / ext["data"]["train_csv"]), "environment": environment(),
            "started": started}
    meta_file.write_text(json.dumps(meta, indent=2))
    log(f"{run_id}: device {device}, amp {amp}, {len(train_set)} train / {len(dev_set)} dev images, "
        f"{steps} steps per epoch, lr {train_cfg['lr']}")

    jsd = group.get("jsd_weight", 0.0) if group["augment"] == "augmix" else 0.0
    best, since_best = max([h["dev_top1"] for h in history], default=-1.0), 0
    for epoch in range(start_epoch, train_cfg["epochs"]):
        train_set.set_epoch(epoch)
        loader = DataLoader(train_set, batch_size=bs, shuffle=True, drop_last=True, num_workers=workers,
                            generator=torch.Generator().manual_seed(seed * 1000 + epoch))  # same order on resume
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, loader, optimizer, scheduler, scaler, device, amp, jsd, steps,
                                     group.get("accum_steps", 1))
        t1 = time.time()
        dev_loss, dev_top1, dev_top5 = evaluate_dev(model, dev_loader, device, amp, train_cfg.get("dev_max_batches"))
        row = {"epoch": epoch + 1, "train_loss": train_loss, "dev_loss": dev_loss, "dev_top1": dev_top1,
               "dev_top5": dev_top5, "lr_start": lr_now, "train_s": round(t1 - t0, 1), "dev_s": round(time.time() - t1, 1)}
        history.append(row)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "history": history, "config_hash": fingerprint},
                   ckpt_dir / "last.pt.tmp")
        (ckpt_dir / "last.pt.tmp").replace(ckpt_dir / "last.pt")  # never a half-written checkpoint
        pd.DataFrame(history).to_csv(run_dir / "metrics.csv", index=False)
        log(f"{run_id}: epoch {epoch + 1}/{train_cfg['epochs']} train_loss {train_loss:.4f} dev_loss {dev_loss:.4f} "
            f"dev_top1 {dev_top1:.4f} dev_top5 {dev_top5:.4f} ({row['train_s']}s + {row['dev_s']}s)")
        best, since_best = (dev_top1, 0) if dev_top1 > best else (best, since_best + 1)
        if train_cfg.get("patience") and since_best >= train_cfg["patience"]:
            log(f"{run_id}: early stop (no dev improvement for {since_best} epochs)")
            break

    torch.save(model.state_dict(), ckpt_dir / "final.pt")
    meta.update(status="finished", finished=time.strftime("%Y-%m-%d %H:%M:%S"), epochs_completed=len(history),
                train_seconds=round(sum(h["train_s"] for h in history), 1),
                final_checkpoint_sha256=sha256_file(ckpt_dir / "final.pt"), final_dev=history[-1] if history else None)
    meta_file.write_text(json.dumps(meta, indent=2))
    log(f"{run_id}: finished; final.pt sha256 {meta['final_checkpoint_sha256'][:16]}...")
    log_file.close()
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, help="override the base LR (LR pilot only)")
    args = parser.parse_args()
    base, ext = load_ext_config(args.config)
    run(base, ext, args.group, args.seed, args.lr)


if __name__ == "__main__":
    main()
