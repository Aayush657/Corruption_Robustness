"""Training data for the extension (extension_methodology.md §4). Run from the repository root:

  python -m src.extension.data prepare --config configs/extension/full_resnet50.yaml   # Colab: stream HF train shards
  python -m src.extension.data check   --config configs/extension/full_resnet50.yaml   # leakage checks only

The training images come from the ImageNet-1K TRAINING split (Hugging Face ILSVRC/imagenet-1k, same pinned revision
as the original study). The 10,000 evaluation images are from the VALIDATION split and are never used here.
Output: <data_root>/train_subset.tar (JPEGs, shorter side 256) and data/train_subset/train_subset.csv (names only).
"""
import argparse
import hashlib
import io
import os
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from src.common import ROOT, path

TRAIN_NAME = re.compile(r"(n\d{8})_\d+\.JPEG")  # ImageNet training file names, e.g. n01440764_10026.JPEG
# Hugging Face stores them as n01440764_10026_n01440764.JPEG (class id repeated); the suffix must name the same class
HF_TRAIN_NAME = re.compile(r"((n\d{8})_\d+)(?:_\2)?\.JPEG")


# ---------------------------------------------------------------- building the training subset
def hf_train_rows(parquet_file):
    """Yield (filename, wnid, hf_label, jpeg_bytes) from one Hugging Face train parquet file.
    The file-name form is checked, exactly like the validation adapter in src/prepare_dataset.py."""
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(parquet_file).iter_batches(batch_size=256, columns=["image", "label"]):
        image = batch.column("image")
        for name, label, data in zip(image.field("path").to_pylist(), batch.column("label").to_pylist(),
                                     image.field("bytes").to_pylist()):
            match = HF_TRAIN_NAME.fullmatch(Path(name or "").name)
            if not match:
                raise ValueError(f"{parquet_file}: unexpected training image name {name!r}")
            yield match[1] + ".JPEG", match[2], label, data  # canonical ImageNet name


def resize_short_side(jpeg_bytes, size=256, quality=90):
    """Shorter side -> `size` px (bilinear, as torchvision Resize), saved as JPEG; keeps the training tar small."""
    img = T.Resize(size)(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def build_train_subset(rows, wnids, out_tar, out_csv, per_class, dev_per_class, split_seed, exclude_sha256=frozenset()):
    """rows: iterable of (filename, wnid, hf_label, jpeg_bytes) in a fixed order (sorted shard order).
    Keeps the first `per_class` images of every class, then splits each class into train/dev with a seeded
    permutation. Stops reading as soon as every class is full. Returns the subset table.
    exclude_sha256: images byte-identical to an evaluation image are skipped (the next image of the class is used)."""
    index = {w: i for i, w in enumerate(wnids)}
    kept = {w: [] for w in wnids}
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    partial = out_tar.with_suffix(".tar.partial")
    n_full = 0
    with tarfile.open(partial, "w") as tar:
        for filename, wnid, hf_label, data in rows:
            assert hf_label == index[wnid], f"label mismatch for {filename}"  # HF label must equal sorted-wnid index
            if len(kept[wnid]) == per_class:
                continue
            sha = hashlib.sha256(data).hexdigest()
            if sha in exclude_sha256:
                print(f"skipped {filename}: byte-identical to an evaluation image", flush=True)
                continue
            small = resize_short_side(data)
            info = tarfile.TarInfo(f"{wnid}/{filename}")
            info.size = len(small)
            tar.addfile(info, io.BytesIO(small))
            kept[wnid].append((filename, sha))
            n_full += len(kept[wnid]) == per_class
            if n_full == len(wnids):
                break
    missing = {w: per_class - len(v) for w, v in kept.items() if len(v) < per_class}
    assert not missing, f"{len(missing)} classes have fewer than {per_class} images"
    rng = np.random.default_rng(split_seed)
    table = []
    for wnid in wnids:
        order = rng.permutation(per_class)  # positions 0..dev_per_class-1 of the permutation become dev
        for rank, k in enumerate(order):
            filename, sha = kept[wnid][k]
            table.append((filename, wnid, index[wnid], "dev" if rank < dev_per_class else "train", sha))
    subset = pd.DataFrame(table, columns=["filename", "wnid", "label", "split", "sha256"]).sort_values("filename")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(out_csv, index=False)
    partial.rename(out_tar)
    return subset


def check_no_leakage(train_table, val_labels_csv, subset_csv):
    """Hard checks that the training data cannot contain evaluation images (extension_methodology.md §4)."""
    names = train_table["filename"]
    assert names.str.fullmatch(TRAIN_NAME.pattern).all(), "a training file is not named like an ImageNet TRAIN image"
    assert names.is_unique, "duplicate training file names"
    assert (names.str[:9] == train_table["wnid"]).all(), "file name prefix and WordNet ID disagree"
    for csv in (val_labels_csv, subset_csv):
        if Path(csv).exists():
            overlap = set(names) & set(pd.read_csv(csv)["filename"])
            assert not overlap, f"{len(overlap)} training files also appear in {Path(csv).name}"
    dev = set(names[train_table["split"] == "dev"])
    assert not dev & set(names[train_table["split"] == "train"]), "train and dev overlap"
    return True


def eval_image_hashes(clean_source_tar):
    """SHA-256 of every original evaluation image (the 10,000 clean source JPEGs)."""
    with tarfile.open(clean_source_tar) as tar:
        return frozenset(hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar.getmembers() if m.isfile())


def check_no_byte_duplicates(train_table, clean_source_tar):
    """Optional: no training image is byte-identical to an original evaluation image (catches exact copies only)."""
    dup = set(train_table["sha256"]) & eval_image_hashes(clean_source_tar)
    assert not dup, f"{len(dup)} training images are byte-identical to evaluation images"
    return True


# ---------------------------------------------------------------- reading the training subset
class TarImages(Dataset):
    """Images stored in one uncompressed tar as <wnid>/<filename>, read by seeking to each member.
    `transform(pil_image, rng)` gets a NumPy generator seeded from (seed, epoch, index); torch's RNG is seeded the
    same way for the crop/flip, so a sample depends only on (seed, epoch, index), not on the number of workers."""

    def __init__(self, tar_path, table, transform, seed=0):
        self.tar_path, self.transform, self.seed, self.epoch = str(tar_path), transform, seed, 0
        self.keys = list(table["wnid"] + "/" + table["filename"])
        self.labels = table["label"].to_numpy()
        with tarfile.open(self.tar_path) as tar:
            where = {m.name: (m.offset_data, m.size) for m in tar.getmembers() if m.isfile()}
        missing = [k for k in self.keys if k not in where]
        assert not missing, f"{len(missing)} images missing from {self.tar_path}, e.g. {missing[:3]}"
        self.where = [where[k] for k in self.keys]
        self._file, self._pid = None, None

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.keys)

    def _read(self, i):
        if self._pid != os.getpid():  # one file handle per data-loader worker process
            self._file, self._pid = open(self.tar_path, "rb"), os.getpid()
        offset, size = self.where[i]
        self._file.seek(offset)
        return Image.open(io.BytesIO(self._file.read(size))).convert("RGB")

    def __getitem__(self, i):
        img = self._read(i)
        rng = np.random.default_rng([self.seed, self.epoch, i])
        with torch.random.fork_rng(devices=[]):  # do not disturb the global torch RNG
            torch.manual_seed(int(rng.integers(2**62)))
            x = self.transform(img, rng)
        return x, int(self.labels[i])


def main():
    from src.extension.config import load_ext_config
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare", "check"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    base, ext = load_ext_config(args.config)
    d = ext["data"]
    out_csv = ROOT / d["train_csv"]
    clean_source = path(base, "data_root") / "clean_source.tar"
    if args.step == "prepare":
        from huggingface_hub import HfApi, hf_hub_download
        hf = base["imagenet_val"]  # same dataset and pinned revision as the original validation images
        token = os.environ.get("HF_TOKEN")
        shards = sorted(f for f in HfApi().list_repo_files(hf["hf_repo"], repo_type="dataset", revision=hf["hf_revision"],
                                                           token=token) if re.fullmatch(r"data/train-.*\.parquet", f))
        print(f"{len(shards)} train shards at revision {hf['hf_revision']}")

        def rows():
            for shard in shards:  # downloaded one at a time and deleted after reading, so disk use stays small
                local = hf_hub_download(hf["hf_repo"], shard, repo_type="dataset", revision=hf["hf_revision"], token=token,
                                        local_dir="/tmp/hf_train")
                print("reading", shard, flush=True)
                yield from hf_train_rows(local)
                os.remove(local)

        wnids = list(pd.read_csv(ROOT / "data/subset/wnid_to_index.csv")["wnid"])
        exclude = eval_image_hashes(clean_source) if clean_source.exists() else frozenset()
        table = build_train_subset(rows(), wnids, path(base, "data_root") / d["train_tar"], out_csv,
                                   d["images_per_class"], d["dev_per_class"], d["split_seed"], exclude)
    else:
        table = pd.read_csv(out_csv)
    check_no_leakage(table, path(base, "val_labels_csv"), path(base, "subset_csv"))
    if clean_source.exists():
        check_no_byte_duplicates(table, clean_source)
        print("no training image is byte-identical to an evaluation image")
    print(f"leakage checks passed: {len(table)} training-split images "
          f"({(table['split'] == 'train').sum()} train, {(table['split'] == 'dev').sum()} dev)")


if __name__ == "__main__":
    main()
