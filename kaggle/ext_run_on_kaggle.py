"""Extension fallback when Colab has no GPU (2026-12-03): the remaining training runs on a Kaggle GPU T4.
Pushed as a Kaggle script by kaggle/ext_colab.py; reads the private dataset that `ext_colab.py upload` made.
Same code, config and commands as logs/e6.sh on Colab: D seed 0 (accum_steps 2), trained then evaluated.
Output (/kaggle/working/ext_outputs): experiments/... (without last.pt) and predictions/extension/<run>/.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

CONFIG = "configs/extension/full_resnet50.yaml"
RUNS = [("D_augmix", 0)]  # B and C seed 2 finished on Colab (2026-12-03); D lost its T4 before epoch 1
IN = Path(glob.glob("/kaggle/input/**/ext_md5.json", recursive=True)[0]).parent
WORK = Path("/kaggle/working")
PROJECT, DATA, OUT = WORK / "project", WORK / "p50_data", WORK / "ext_outputs"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=PROJECT, env=dict(os.environ, P50_DATA_ROOT=str(DATA)))


def save_outputs():
    """Copy whatever finished into OUT, so a failure in a later run does not lose the earlier ones."""
    for group, seed in RUNS:
        run = PROJECT / "experiments" / "resnet50" / group / f"seed_{seed}"
        pred = PROJECT / "predictions" / "extension" / f"{group}_s{seed}"
        if run.exists():
            dst = OUT / run.relative_to(PROJECT)
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(run, dst, ignore=shutil.ignore_patterns("last.pt"))  # last.pt is only for resuming
        if pred.exists():
            dst = OUT / pred.relative_to(PROJECT)
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(pred, dst)


expected = json.loads((IN / "ext_md5.json").read_text())
for name, h in expected.items():
    assert md5(IN / name) == h, f"{name}: differs from the Google Drive copy"
print(f"{len(expected)} files: same MD5 as on Google Drive", flush=True)

shutil.rmtree(PROJECT, ignore_errors=True)
with tarfile.open(IN / "project_code.tar.bin") as t:
    t.extractall(PROJECT)
(DATA / "conditions").mkdir(parents=True, exist_ok=True)
for name in expected:
    if name != "project_code.tar.bin":  # read-only input under its original file name (Kaggle unpacks .tar uploads)
        tar = name.removesuffix(".bin")
        link = DATA / tar if tar in ("clean_source.tar", "train_subset.tar") else DATA / "conditions" / tar
        link.unlink(missing_ok=True)
        link.symlink_to(IN / name)

OUT.mkdir(parents=True, exist_ok=True)
sh(f"nvidia-smi -L && python -c \"import platform, torch, torchvision; assert torch.cuda.is_available(), 'no GPU'; "
   f"print('python', platform.python_version(), '| torch', torch.__version__, '| torchvision', torchvision.__version__, "
   f"'| gpu', torch.cuda.get_device_name(0))\" | tee {OUT}/environment.txt")
try:
    for group, seed in RUNS:
        sh(f"python -m src.extension.train --config {CONFIG} --group {group} --seed {seed}")
        sh(f"python -m src.extension.evaluate --config {CONFIG} --run experiments/resnet50/{group}/seed_{seed}")
        save_outputs()
        print(f"{group}_s{seed}: DONE", flush=True)
finally:
    save_outputs()
    shutil.rmtree(PROJECT, ignore_errors=True)
    shutil.rmtree(DATA, ignore_errors=True)  # only the outputs stay in /kaggle/working
    print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()), flush=True)
print("ALL_DONE")
