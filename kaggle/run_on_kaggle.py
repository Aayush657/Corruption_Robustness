"""Step 7 on Kaggle (fallback when Colab has no GPU, 2026-11-24). Same code, settings and commands as step 7 of
notebooks/colab_run.ipynb; only the machine differs (recorded in results/environment.txt).

In a Kaggle notebook with the private dataset from upload_from_colab.py attached, accelerator "GPU T4" and
internet on (torchvision downloads the four weight files), run:
    import glob; s = glob.glob('/kaggle/input/**/run_on_kaggle.py', recursive=True)[0]
    !python {s}
Output: /kaggle/working/p50_outputs/{predictions,results}.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

IN = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
PROJECT, DATA, OUT = WORK / "project", WORK / "p50_data", WORK / "p50_outputs"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=PROJECT, env=dict(os.environ, P50_DATA_ROOT=str(DATA)))


expected = json.loads((IN / "md5.json").read_text())
for name, h in expected.items():
    assert md5(IN / name) == h, f"{name}: differs from the Google Drive copy"
print(f"{len(expected)} files: same MD5 as on Google Drive", flush=True)

shutil.rmtree(PROJECT, ignore_errors=True)
with tarfile.open(IN / "project_code.tar.bin") as t:
    t.extractall(PROJECT)
(DATA / "conditions").mkdir(parents=True, exist_ok=True)
for name in expected:
    if name != "project_code.tar.bin":
        tar = name.removesuffix(".bin")
        link = DATA / tar if tar == "clean_source.tar" else DATA / "conditions" / tar
        link.unlink(missing_ok=True)
        link.symlink_to(IN / name)  # read-only input, original file name

sh("python -m src.prepare_dataset validate")
sh("mkdir -p results && python -c \"import platform, torch, torchvision; "
   "print('python', platform.python_version()); "
   "print('torch', torch.__version__, '| torchvision', torchvision.__version__); "
   "print('cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0))\" > results/environment.txt "
   "&& pip freeze >> results/environment.txt && head -3 results/environment.txt")
sh("python -m src.inference run")
sh("python -m src.inference official")

shutil.rmtree(OUT, ignore_errors=True)
for d in ("predictions", "results"):
    shutil.copytree(PROJECT / d, OUT / d)
shutil.rmtree(PROJECT)
shutil.rmtree(DATA)  # only the outputs stay in /kaggle/working (no data copies in the saved output)
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))
