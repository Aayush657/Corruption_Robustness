"""Extension fallback when Colab has no GPU (2026-12-03): run the remaining training runs on a free Kaggle T4.
Run on a Colab CPU runtime from the project folder on Drive (Drive mounted, P50_DATA_ROOT set, KAGGLE_API_TOKEN
from Colab Secrets):
    python kaggle/ext_colab.py upload <kaggle-username>   # PRIVATE dataset: train/eval data + code + MD5 list
    python kaggle/ext_colab.py reupload <kaggle-username> # same, as a new version of the existing dataset
    python kaggle/ext_colab.py push <kaggle-username>     # start kaggle/ext_run_on_kaggle.py on a GPU T4
    python kaggle/ext_colab.py fetch <kaggle-username>    # after it finished: copy the runs back into this folder
Status while it runs: `kaggle kernels status <kaggle-username>/p50-ext-runs`.
Nothing on Drive is changed by upload/push. fetch only adds the new runs; a run that already finished here is kept.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import condition_name, list_conditions, load_config, path  # noqa: E402

DATASET, KERNEL = "p50-ext-data", "p50-ext-runs"
CODE = ["src", "configs", "config.yaml", "demo.py", "data/subset", "data/train_subset"]  # augment.py imports demo
RUNS = [("D_augmix", 0)]  # must match ext_run_on_kaggle.py


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def upload(user, stage=Path("/content/p50_ext_kaggle"), new_version=False):
    cfg = load_config()
    data = path(cfg, "data_root")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    # Kaggle unpacks uploaded archives, so every tar gets a ".bin" suffix; ext_run_on_kaggle.py restores the names.
    files = {"clean_source.tar.bin": data / "clean_source.tar", "train_subset.tar.bin": data / "train_subset.tar"}
    for c, s in list_conditions(cfg):
        files[f"{condition_name(c, s)}.tar.bin"] = data / "conditions" / f"{condition_name(c, s)}.tar"
    with tarfile.open(stage / "project_code.tar.bin", "w") as t:
        for p in CODE:
            t.add(ROOT / p, arcname=p, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    hashes = {"project_code.tar.bin": md5(stage / "project_code.tar.bin")}
    for name, src in files.items():
        (stage / name).symlink_to(src.resolve())  # no 2nd copy on the Colab disk; MD5 is checked again on Kaggle
        hashes[name] = md5(src)
        print(f"{name}  {hashes[name]}  {src.stat().st_size / 1e6:.0f} MB", flush=True)
    assert len(hashes) == 34, len(hashes)  # code + clean_source + train_subset + 31 conditions
    (stage / "ext_md5.json").write_text(json.dumps(hashes, indent=1))
    (stage / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "other"}]}))
    if new_version:  # the dataset exists already: replace its files with this upload
        subprocess.run(["kaggle", "datasets", "version", "-p", str(stage), "-m", "code bundle with demo.py"], check=True)
    else:
        subprocess.run(["kaggle", "datasets", "create", "-p", str(stage)], check=True)  # private unless --public


def push(user, stage=Path("/content/p50_ext_kernel")):
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy(ROOT / "kaggle" / "ext_run_on_kaggle.py", stage)
    (stage / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{KERNEL}", "title": KERNEL, "code_file": "ext_run_on_kaggle.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "machine_shape": "NvidiaTeslaT4",
        "enable_internet": "true",  # torchvision downloads the ResNet-50 weights
        "dataset_sources": [f"{user}/{DATASET}"], "competition_sources": [], "kernel_sources": []}))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(stage)], check=True)


def fetch(user, stage=Path("/content/p50_ext_out")):
    shutil.rmtree(stage, ignore_errors=True)
    subprocess.run(["kaggle", "kernels", "output", f"{user}/{KERNEL}", "-p", str(stage)], check=True)
    out = next(stage.rglob("environment.txt")).parent  # .../ext_outputs
    print((out / "environment.txt").read_text())
    for group, seed in RUNS:
        run = Path("experiments/resnet50") / group / f"seed_{seed}"
        pred = Path("predictions/extension") / f"{group}_s{seed}"
        new_meta = out / run / "metadata.json"
        if not new_meta.exists() or json.loads(new_meta.read_text())["status"] != "finished":
            print(f"{group}_s{seed}: not finished on Kaggle, nothing copied")
            continue
        if len(list((out / pred).glob("*.csv.gz"))) != 31:
            print(f"{group}_s{seed}: trained but not fully evaluated on Kaggle, nothing copied")
            continue
        old_meta = ROOT / run / "metadata.json"
        if old_meta.exists() and json.loads(old_meta.read_text())["status"] == "finished":
            print(f"{group}_s{seed}: already finished on Colab, Kaggle copy not used")
            continue
        if (ROOT / run).exists():  # an interrupted Colab attempt: kept for the record, out of the analysis' way
            keep = ROOT / "experiments/_interrupted_colab" / f"{group}_seed_{seed}"
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(ROOT / run), str(keep))
        shutil.rmtree(ROOT / pred, ignore_errors=True)  # partial Colab predictions, if any
        shutil.copytree(out / run, ROOT / run)
        shutil.copytree(out / pred, ROOT / pred)
        print(f"{group}_s{seed}: copied from Kaggle")
    shutil.copy(out / "environment.txt", ROOT / "experiments/kaggle_environment.txt")


if __name__ == "__main__":
    reupload = lambda user: upload(user, new_version=True)  # noqa: E731
    {"upload": upload, "reupload": reupload, "push": push, "fetch": fetch}[sys.argv[1]](sys.argv[2])
