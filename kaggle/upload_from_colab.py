"""Step 7 fallback when Colab has no GPU (2026-11-24): copy the inputs of the full run from Google Drive into a
PRIVATE Kaggle dataset, then run kaggle/run_on_kaggle.py in a Kaggle notebook (GPU T4).

Run on Colab from the project folder, after Setup (Drive mounted, P50_DATA_ROOT set):
    KAGGLE_API_TOKEN=<from Colab Secrets> python kaggle/upload_from_colab.py <kaggle-username>
Uploads: the 31 condition files, clean_source.tar, the code (src/, config.yaml, data/subset/, ...),
run_on_kaggle.py and md5.json (checked again on Kaggle). Nothing is changed on Drive.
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

SLUG = "p50-imagenet-c-subset"
CODE = ["src", "config.yaml", "reproduce.py", "requirements.txt", "data/subset"]


def copy_with_md5(src, dst):
    h = hashlib.md5()
    with open(src, "rb") as f, open(dst, "wb") as g:
        while chunk := f.read(1 << 24):
            h.update(chunk)
            g.write(chunk)
    return h.hexdigest()


def main(user, stage=Path("/content/p50_kaggle")):
    cfg = load_config()
    data = path(cfg, "data_root")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    # Kaggle unpacks uploaded archives, so every tar gets a ".bin" suffix; run_on_kaggle.py restores the names.
    files = {"clean_source.tar.bin": data / "clean_source.tar"}
    for c, s in list_conditions(cfg):
        files[f"{condition_name(c, s)}.tar.bin"] = data / "conditions" / f"{condition_name(c, s)}.tar"
    with tarfile.open(stage / "project_code.tar.bin", "w") as t:
        for p in CODE:
            t.add(ROOT / p, arcname=p, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    shutil.copy(ROOT / "kaggle" / "run_on_kaggle.py", stage)
    md5 = {"project_code.tar.bin": hashlib.md5((stage / "project_code.tar.bin").read_bytes()).hexdigest()}
    for name, src in files.items():
        md5[name] = copy_with_md5(src, stage / name)
        print(f"{name}  {md5[name]}  {(stage / name).stat().st_size / 1e6:.0f} MB", flush=True)
    assert len(md5) == 33, len(md5)  # code + clean_source + 31 conditions
    (stage / "md5.json").write_text(json.dumps(md5, indent=1))
    (stage / "dataset-metadata.json").write_text(json.dumps(
        {"title": SLUG, "id": f"{user}/{SLUG}", "licenses": [{"name": "other"}]}))
    subprocess.run(["kaggle", "datasets", "create", "-p", str(stage)], check=True)  # private unless --public


if __name__ == "__main__":
    main(sys.argv[1])
