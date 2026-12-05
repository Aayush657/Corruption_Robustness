"""Extension: model setup, loss, optimiser step, checkpoint/resume, evaluation schema v2 and manifest (CPU, synthetic)."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.extension import synthetic_pilot as sp
from src.extension import train as tr
from src.extension.evaluate import agreement_with_original, evaluate_run, predict_v2, write_manifest

WEIGHTS_CACHED = (Path(torch.hub.get_dir()) / "checkpoints" / "resnet50-0676ba61.pth").exists()


def test_random_init_model_is_fully_trainable():
    model = tr.build_model({"arch": "resnet18", "weights": None})
    assert all(p.requires_grad for p in model.parameters())
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 1000)


@pytest.mark.skipif(not WEIGHTS_CACHED, reason="needs the cached ResNet-50 weights (no download in unit tests)")
def test_pretrained_checkpoint_is_unfrozen_but_original_loader_still_frozen():
    from src.models import load_model
    model = tr.build_model({"arch": "resnet50", "weights": "ResNet50_Weights.IMAGENET1K_V1"})
    assert model.weight_file == "resnet50-0676ba61.pth" and all(p.requires_grad for p in model.parameters())
    frozen, _ = load_model("resnet50", "ResNet50_Weights.IMAGENET1K_V1")  # the baseline loader is unchanged
    assert not any(p.requires_grad for p in frozen.parameters()) and not frozen.training


def test_augmix_loss_reduces_to_cross_entropy_when_views_agree():
    torch.manual_seed(0)
    logits, y = torch.randn(4, 10), torch.tensor([1, 2, 3, 4])
    same = torch.cat([logits] * 3)
    assert torch.isclose(tr.augmix_loss(same, y, 12.0), F.cross_entropy(logits, y), atol=1e-5)
    different = torch.cat([logits, torch.randn(4, 10), torch.randn(4, 10)])
    assert tr.augmix_loss(different, y, 12.0) > F.cross_entropy(logits, y) + 0.01  # JSD > 0 when views disagree


def test_backprop_and_optimizer_step_reduce_loss():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 3))
    x, y = torch.randn(8, 3, 2, 2), torch.randint(0, 3, (8,))
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    before = copy.deepcopy(model.state_dict())
    losses = []
    for _ in range(20):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert not torch.equal(before["1.weight"], model.state_dict()["1.weight"])


def test_gradient_accumulation_gives_the_same_step_as_one_batch():
    # no BatchNorm here: with BatchNorm the parts' batch statistics differ (the documented Group D deviation)
    torch.manual_seed(0)
    views = [torch.randn(8, 3, 2, 2) for _ in range(3)]  # AugMix batch: (clean, augmix_1, augmix_2)
    y = torch.randint(0, 3, (8,))
    weights = []
    for accum in (1, 2):
        torch.manual_seed(1)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 3))
        opt = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        loss = tr.train_one_epoch(model, [(views, y)], opt, sched, scaler, torch.device("cpu"), False, 12.0, None, accum)
        weights.append((loss, model[1].weight.detach().clone()))
    assert abs(weights[0][0] - weights[1][0]) < 1e-5
    assert torch.allclose(weights[0][1], weights[1][1], atol=1e-6)


def test_cpu_autocast_is_a_no_op():
    import contextlib
    assert isinstance(tr.autocast(torch.device("cpu"), amp=True), contextlib.nullcontext)


def small_ext(ext, out):
    ext = copy.deepcopy(ext)
    ext["out"] = {"experiments_dir": str(out / "experiments"), "predictions_dir": str(out / "predictions"),
                  "results_dir": str(out / "results")}
    ext["train"].update(epochs=2, max_steps_per_epoch=1, dev_max_batches=1)
    return ext


def test_interrupted_training_resumes_to_identical_weights(tmp_path, monkeypatch):
    # CPU on purpose: GPU (cuDNN + FP16) training is not bit-deterministic, so exact resume is only checkable on CPU
    base, ext = sp.setup(tmp_path)
    straight = tr.run(base, small_ext(ext, tmp_path / "a"), "C_corruption_aware", 0, device=torch.device("cpu"))

    calls = {"n": 0}
    real = tr.train_one_epoch

    def crash_in_second_epoch(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # e.g. a Colab session ending
        return real(*args, **kwargs)

    monkeypatch.setattr(tr, "train_one_epoch", crash_in_second_epoch)
    ext_b = small_ext(ext, tmp_path / "b")
    with pytest.raises(KeyboardInterrupt):
        tr.run(base, ext_b, "C_corruption_aware", 0, device=torch.device("cpu"))
    run_dir = Path(ext_b["out"]["experiments_dir"]) / "resnet18" / "C_corruption_aware" / "seed_0"
    assert json.loads((run_dir / "metadata.json").read_text())["status"] == "running"
    monkeypatch.setattr(tr, "train_one_epoch", real)
    resumed = tr.run(base, ext_b, "C_corruption_aware", 0, device=torch.device("cpu"))
    assert "resumed after epoch 1" in (resumed / "log.txt").read_text()
    a = torch.load(straight / "checkpoints" / "final.pt")
    b = torch.load(resumed / "checkpoints" / "final.pt")
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-6) for k in a)  # same as never interrupted
    m = pd.read_csv(resumed / "metrics.csv")
    assert list(m.columns) == ["epoch", "train_loss", "dev_loss", "dev_top1", "dev_top5", "lr_start", "train_s", "dev_s"]
    assert list(m["epoch"]) == [1, 2] and m["lr_start"].iloc[1] < m["lr_start"].iloc[0]  # cosine schedule decays
    meta = json.loads((resumed / "metadata.json").read_text())
    assert meta["status"] == "finished" and len(meta["final_checkpoint_sha256"]) == 64
    for key in ("git_commit", "python", "torch", "device"):
        assert key in meta["environment"]

    # a finished run is never overwritten; changed settings are refused
    mtime = (resumed / "checkpoints" / "final.pt").stat().st_mtime
    tr.run(base, ext_b, "C_corruption_aware", 0)
    assert (resumed / "checkpoints" / "final.pt").stat().st_mtime == mtime
    ext_b["train"]["lr"] = 0.5
    with pytest.raises(RuntimeError, match="different settings"):
        tr.run(base, ext_b, "C_corruption_aware", 0)


def test_predict_v2_confidence_columns_are_consistent():
    torch.manual_seed(0)
    model = tr.build_model({"arch": "resnet18", "weights": None}).eval()
    images = torch.randint(0, 256, (6, 3, 224, 224), dtype=torch.uint8)
    labels = np.array([0, 1, 2, 3, 4, 5])
    r = predict_v2(model, images, labels, torch.device("cpu"), "fp32", batch_size=4)
    # recompute the full softmax to check the stored summary numbers
    from src.models import IMAGENET_MEAN, IMAGENET_STD
    x = (images.float() / 255 - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        p = model(x).softmax(1).numpy()
    assert np.array_equal(r["pred_label"], p.argmax(1))
    assert np.allclose(r["confidence"], p.max(1), atol=1e-6)
    assert np.allclose(r["p_true"], p[np.arange(6), labels], atol=1e-6)
    onehot = np.eye(1000)[labels]
    assert np.allclose(1 - 2 * r["p_true"] + r["sum_p_sq"], ((p - onehot) ** 2).sum(1), atol=1e-5)  # Brier identity
    assert np.array_equal(r["top5_correct"], (np.argsort(-p, 1)[:, :5] == labels[:, None]).any(1))
    with pytest.raises(AssertionError):
        predict_v2(model, images, labels, torch.device("cpu"), "fp16", 4)  # FP16 only on GPU


def test_slow_git_is_recorded_as_unknown_not_a_crash(monkeypatch):
    import subprocess
    real = subprocess.run

    def slow_git(cmd, *args, **kwargs):  # git status on a Drive mount can exceed the timeout
        if cmd[0] == "git":
            raise subprocess.TimeoutExpired(cmd, 60)
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", slow_git)
    env = tr.environment()
    assert env["git_commit"] == "unknown" and env["git_dirty"] == "unknown"


def test_predict_v2_breaks_ties_like_the_original_argmax():
    # FP16 logits are often exactly tied; src/inference.predict uses argmax (lower class index wins), topk does not
    torch.manual_seed(0)
    logits = torch.randn(64, 1000)
    logits[:, 5] = logits.max(1).values + 1
    logits[:, 900] = logits[:, 5]
    class Fixed(torch.nn.Module):
        def forward(self, x):
            return logits[:len(x)]

    model = Fixed()
    r = predict_v2(model, torch.zeros(64, 3, 224, 224, dtype=torch.uint8), np.full(64, 900), torch.device("cpu"), "fp32", 64)
    assert (r["pred_label"] == 5).all() and r["top5_correct"].all()


def test_evaluation_schema_manifest_resume_and_agreement(tmp_path):
    import reproduce
    from src.common import condition_name, list_conditions

    base, ext = sp.setup(tmp_path)
    ext = small_ext(ext, tmp_path)
    out = evaluate_run(base, ext, "A")
    df = pd.read_csv(out / "clean_0.csv.gz")
    v1 = ["image_id", "filename", "wnid", "true_label", "model", "corruption", "severity", "pred_label", "correct"]
    assert list(df.columns) == v1 + ["run_id", "group", "seed", "confidence", "p_true", "sum_p_sq", "top5_correct"]
    assert len(df) == 20 and df["filename"].is_unique and df["confidence"].between(0, 1).all()
    assert json.loads((out / "run_info.json").read_text())["schema_version"] == 2
    reproduce.check_manifest(out)                          # the ORIGINAL manifest checker accepts the v2 folder
    stamp = (out / "clean_0.csv.gz").stat().st_mtime
    evaluate_run(base, ext, "A")                           # resumable: finished conditions are skipped
    assert (out / "clean_0.csv.gz").stat().st_mtime == stamp

    # agreement with "original" v1 predictions: identical -> 1.0; one changed prediction -> lower
    v1_dir = Path(base["paths"]["predictions_dir"])
    v1_dir.mkdir()
    for c, s in list_conditions(base):
        d = pd.read_csv(out / f"{condition_name(c, s)}.csv.gz")[v1].assign(model="resnet50")
        d.to_csv(v1_dir / f"{condition_name(c, s)}.csv", index=False)
    table, ok = agreement_with_original(base, ext, out)
    assert ok and table["agreement"].eq(1.0).all()
    d = pd.read_csv(v1_dir / "clean_0.csv")
    d.loc[0, "pred_label"] = (d.loc[0, "pred_label"] + 1) % 1000
    d.to_csv(v1_dir / "clean_0.csv", index=False)
    table, ok = agreement_with_original(base, ext, out)
    assert not ok and table["agreement"].min() == pytest.approx(19 / 20)

    with open(out / "MANIFEST.sha256", "a") as f:          # a tampered manifest is caught
        f.write("0" * 64 + "  clean_0.csv\n")
    write_manifest(out)                                    # rewriting from the files repairs it
    reproduce.check_manifest(out)
