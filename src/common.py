"""Small shared helpers: read config.yaml, resolve paths and list the 31 conditions."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # repository root


def load_config(path=ROOT / "config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Colab: point the large-data folder at Google Drive without editing the file.
    if os.environ.get("P50_DATA_ROOT"):
        cfg["paths"]["data_root"] = os.environ["P50_DATA_ROOT"]
    return cfg


def path(cfg, key):
    """Return paths.<key> from the config as an absolute Path (relative = relative to the repo)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def list_conditions(cfg):
    """The 31 conditions in a fixed order: ('clean', 0) first, then corruption-major,
    severities 1-5 -> [('clean', 0), ('gaussian_noise', 1), ..., ('jpeg_compression', 5)]."""
    conditions = [("clean", 0)]
    for corruption in cfg["corruptions"]:
        conditions += [(corruption, s) for s in cfg["severities"]]
    return conditions


def prediction_file(pred_dir, name):
    """predictions/<name>, or its gzip copy <name>.gz (the GitHub repo stores gzip copies to stay small).
    pandas reads either; reproduce.py checks the decompressed bytes against MANIFEST.sha256."""
    plain = Path(pred_dir) / name
    gz = plain.with_name(plain.name + ".gz")
    return gz if not plain.exists() and gz.exists() else plain


def condition_name(corruption, severity):
    return f"{corruption}_{severity}"  # e.g. "clean_0", "motion_blur_3"
