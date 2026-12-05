"""End-to-end SYNTHETIC pilot (CPU, a few minutes): make fake data -> build the training subset with the real
`build_train_subset` -> train B, C, D -> resume check -> evaluate A, B, C, D on 31 fake conditions -> full analysis.

  python -m src.extension.synthetic_pilot            # outputs in experiments/synthetic_pilot/ (git-ignored)

The images are random coloured noise and the network is a randomly initialised ResNet-18, so every number this
produces is MEANINGLESS as a robustness result. It only proves that the pipeline runs and that its files fit together.
"""
import argparse
import io
import shutil
import tarfile

import numpy as np
import pandas as pd
from PIL import Image

from demo import corrupt
from src.common import ROOT, condition_name, list_conditions, load_config
from src.extension.analysis import training_analysis
from src.extension.config import load_ext_config
from src.extension.data import build_train_subset
from src.extension.evaluate import evaluate_run
from src.extension.train import run as train_run


def fake_image(label, rng, size):
    """Noise with a class-dependent colour, so the classes are learnable in principle."""
    tint = np.array([(label * 70) % 256, (label * 140) % 256, (label * 210) % 256])
    return np.clip(rng.normal(tint, 60, (size, size, 3)), 0, 255).astype(np.uint8)


def jpeg(u8, quality=85):
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def make_fake_data(tmp, base, n_classes, train_per_class, eval_per_class):
    rng = np.random.default_rng(0)
    wnids = list(pd.read_csv(ROOT / "data/subset/wnid_to_index.csv")["wnid"])[:n_classes]  # labels 0..n_classes-1
    rows = [(f"{w}_{i + 1}.JPEG", w, c, jpeg(fake_image(c, rng, 256), 95))
            for i in range(train_per_class) for c, w in enumerate(wnids)]  # classes interleaved like shuffled shards
    data = tmp / "data"
    # evaluation side: a fake "validation subset" and 31 condition tars of 224x224 JPEGs
    subset = pd.DataFrame([(f"ILSVRC2012_val_{c * eval_per_class + i + 1:08d}.JPEG", w, c)
                           for c, w in enumerate(wnids) for i in range(eval_per_class)],
                          columns=["filename", "wnid", "label"])
    subset.to_csv(tmp / "subset.csv", index=False)
    subset[["filename", "wnid"]].to_csv(tmp / "val_labels.csv", index=False)
    clean = {r.filename: fake_image(r.label, rng, 224) for r in subset.itertuples()}
    (data / "conditions").mkdir(parents=True)
    for c, s in list_conditions(base):
        with tarfile.open(data / "conditions" / f"{condition_name(c, s)}.tar", "w") as tar:
            for r in subset.itertuples():
                x = clean[r.filename].astype(np.float32) / 255
                img = x if c == "clean" else corrupt(x, c, s, seed=len(r.filename) + s)
                blob = jpeg((img * 255).round().astype(np.uint8))
                info = tarfile.TarInfo(f"{r.wnid}/{r.filename}")
                info.size = len(blob)
                tar.addfile(info, io.BytesIO(blob))
    return rows, wnids


def setup(tmp, n_classes=4, train_per_class=6, eval_per_class=5):
    """Fake data + configs pointing only at `tmp`. Returns (base, ext)."""
    base = load_config()
    base["paths"].update(data_root=str(tmp / "data"), subset_csv=str(tmp / "subset.csv"),
                         val_labels_csv=str(tmp / "val_labels.csv"), predictions_dir=str(tmp / "v1_predictions"),
                         results_dir=str(tmp / "results"))
    _, ext = load_ext_config("configs/extension/smoke_synthetic.yaml")
    ext["data"]["train_csv"] = str(tmp / "train_subset.csv")
    ext["out"] = {"experiments_dir": str(tmp / "experiments"), "predictions_dir": str(tmp / "predictions"),
                  "results_dir": str(tmp / "results_extension")}
    rows, wnids = make_fake_data(tmp, base, n_classes, train_per_class, eval_per_class)
    d = ext["data"]
    d["images_per_class"], d["dev_per_class"] = train_per_class, 2
    build_train_subset(rows, wnids, tmp / "data" / d["train_tar"], tmp / "train_subset.csv",
                       d["images_per_class"], d["dev_per_class"], d["split_seed"])
    return base, ext


def run(tmp, groups=("B_standard", "C_corruption_aware", "D_augmix"), seeds=(0, 1)):
    base, ext = setup(tmp)
    run_dirs = [train_run(base, ext, g, s) for g in groups for s in seeds]
    evaluate_run(base, ext, "A")
    for d in run_dirs:
        evaluate_run(base, ext, str(d))
    return base, ext, run_dirs, training_analysis(base, ext)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "experiments" / "synthetic_pilot"))
    args = parser.parse_args()
    tmp = ROOT / args.out
    shutil.rmtree(tmp, ignore_errors=True)  # only this pilot's own folder
    tmp.mkdir(parents=True)
    _, ext, run_dirs, decisions = run(tmp)
    print("\nSYNTHETIC PILOT (random images, random-init ResNet-18): the numbers below are meaningless.")
    print(pd.read_csv(tmp / "results_extension" / "comparison_families.csv").to_string(index=False))
    print({k: v["verdict"] for k, v in decisions.items() if isinstance(v, dict) and "verdict" in v})


if __name__ == "__main__":
    main()
