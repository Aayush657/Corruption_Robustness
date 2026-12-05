"""Read an extension config (configs/extension/*.yaml) together with the original config.yaml.

The original config is never edited: the extension config only points at it (`base_config`) and adds its own
settings. The frozen holdout split is read from its own file so training and analysis always use the same one."""
import hashlib
import json

import yaml

from src.common import ROOT, load_config


def load_ext_config(ext_path):
    with open(ROOT / ext_path) as f:  # ROOT / an absolute path gives that absolute path
        ext = yaml.safe_load(f)
    base = load_config(ROOT / ext.get("base_config", "config.yaml"))
    with open(ROOT / ext["holdout_split"]) as f:
        ext["split"] = yaml.safe_load(f)
    split = ext["split"]
    every = split["seen"] + split["heldout_type"] + split["heldout_family"]
    assert sorted(every) == sorted(base["corruptions"]), "the holdout split must use each of the six corruptions once"
    return base, ext


def config_hash(d):
    """Short fingerprint of a settings dict; a run refuses to resume if its settings changed."""
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]
