"""Dataset preparation (phases 1-2). Run from the repository root:

  python -m src.prepare_dataset labels --src P       # 50,000 validation labels from the Hugging Face parquet folder P
  python -m src.prepare_dataset subset               # fix the 10,000-image subset from the 50,000 validation labels
  python -m src.prepare_dataset imagenet_c           # stream the 4 Zenodo archives; keep only subset files of the 6 corruptions
  python -m src.prepare_dataset clean_source --src P # copy the 10,000 original validation JPEGs (parquet folder, folder or .tar) into one tar
  python -m src.prepare_dataset matched_clean        # resize 256 -> centre crop 224 -> JPEG quality 85, as ImageNet-C did
  python -m src.prepare_dataset validate             # every condition holds exactly the 10,000 subset files

Large outputs (one .tar of JPEGs per condition) go to <data_root>/conditions/; small text files go to data/subset/.
Storing each condition as ONE tar keeps Google Drive fast (300,000 loose files would be very slow on Drive).
"""
import argparse
import hashlib
import http.client
import io
import re
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

from src.common import condition_name, list_conditions, load_config, path


# ---------------------------------------------------------------- ImageNet validation set from Hugging Face
# Dataset ILSVRC/imagenet-1k (gated: each user accepts the ImageNet terms on its page). Its validation
# parquet files keep every original file name with the class WordNet ID appended, e.g.
# ILSVRC2012_val_00000001_n01751748.JPEG = ImageNet-C's n01751748/ILSVRC2012_val_00000001.JPEG.
HF_NAME = re.compile(r"(ILSVRC2012_val_\d{8})_(n\d{8})\.JPEG")


def hf_validation_rows(parquet_dir):
    """Yield (filename, wnid, hf_label, original_jpeg_bytes) for every image in <parquet_dir>/validation-*.parquet."""
    import pyarrow.parquet as pq  # only this route needs pyarrow
    files = sorted(Path(parquet_dir).glob("validation-*.parquet"))
    assert files, f"no validation-*.parquet files in {parquet_dir}"
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=256, columns=["image", "label"]):
            image = batch.column("image")
            for name, label, data in zip(image.field("path").to_pylist(), batch.column("label").to_pylist(),
                                         image.field("bytes").to_pylist()):
                match = HF_NAME.fullmatch(Path(name or "").name)
                if not match:
                    raise ValueError(f"{file.name}: unexpected image name {name!r}, "
                                     "expected ILSVRC2012_val_XXXXXXXX_nXXXXXXXX.JPEG")
                yield match[1] + ".JPEG", match[2], label, data


def hf_val_labels(parquet_dir, out_csv):
    """Write all 50,000 validation file names with their WordNet ID (filename,wnid) from the HF parquet files."""
    rows = pd.DataFrame([r[:3] for r in tqdm(hf_validation_rows(parquet_dir), total=50_000, desc="labels")],
                        columns=["filename", "wnid", "hf_label"])
    assert len(rows) == 50_000 and rows["filename"].is_unique, "expected the 50,000 validation images"
    wnids = sorted(rows["wnid"].unique())
    assert len(wnids) == 1000
    # The WordNet ID in the file name and HF's integer label are two separate records of the class.
    # They must agree, with label = position in sorted WordNet-ID order (the torchvision order).
    assert rows["hf_label"].eq(rows["wnid"].map({w: i for i, w in enumerate(wnids)})).all(), "label mismatch"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows.sort_values("filename")[["filename", "wnid"]].to_csv(out_csv, index=False)
    print(f"labels: {len(rows)} validation images, {len(wnids)} classes -> {out_csv}")


# ---------------------------------------------------------------- subset (D1 §6)
def build_subset(labels_csv, out_csv, seed, per_class):
    """labels_csv: all 50,000 validation images as columns filename,wnid.
    For each class (sorted WordNet IDs) pick `per_class` files at random from the SORTED file list,
    using one fixed seed. Class index = position in sorted WordNet-ID order (torchvision convention)."""
    labels = pd.read_csv(labels_csv)
    assert len(labels) == 50_000 and labels["filename"].is_unique, "expected the 50,000 validation images"
    wnids = sorted(labels["wnid"].unique())
    assert len(wnids) == 1000
    rng = np.random.default_rng(seed)
    rows = []
    for label, wnid in enumerate(wnids):
        files = sorted(labels.loc[labels["wnid"] == wnid, "filename"])
        assert len(files) == 50, wnid
        chosen = sorted(rng.choice(files, size=per_class, replace=False))
        rows += [(f, wnid, label) for f in chosen]
    subset = pd.DataFrame(rows, columns=["filename", "wnid", "label"])
    assert len(subset) == per_class * 1000 and subset["filename"].is_unique
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(out_csv, index=False)
    pd.DataFrame({"wnid": wnids, "index": range(1000)}).to_csv(out_csv.parent / "wnid_to_index.csv", index=False)
    print(f"subset: {len(subset)} images, {subset['wnid'].nunique()} classes -> {out_csv}")


def subset_keys(subset):
    return set(subset["wnid"] + "/" + subset["filename"])  # e.g. "n01440764/ILSVRC2012_val_00000293.JPEG"


# ---------------------------------------------------------------- ImageNet-C download (D1 §6, §14)
class ResumableDownload:
    """Read-only file object over an HTTP download, so tarfile can read the archive as a stream
    without storing it. After a network error it reconnects with an HTTP Range request at the
    current byte position. Every byte read also updates an MD5, checked against Zenodo's."""

    def __init__(self, url, retries=30):
        self.url, self.retries, self.pos = url, retries, 0
        self.md5 = hashlib.md5()
        self._connect()

    def _connect(self):
        headers = {"Range": f"bytes={self.pos}-"} if self.pos else {}
        self.response = urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=120)
        if self.pos and self.response.status != 206:  # server ignored Range: continuing would corrupt data
            raise RuntimeError("server does not support resuming; restart this archive")
        if not self.pos:
            self.total = int(self.response.headers.get("Content-Length", 0)) or None

    def read(self, size=-1):
        for attempt in range(self.retries):
            try:
                data = self.response.read(size)
                if not data and size != 0 and self.total and self.pos < self.total:
                    # http.client returns b"" (no error) when a connection closes early
                    raise ConnectionError("connection closed before the end of the file")
                self.pos += len(data)
                self.md5.update(data)
                return data
            except (OSError, http.client.HTTPException) as err:  # dropped connection, timeout, ...
                print(f"  network error at byte {self.pos:,} ({err}); reconnecting")
                time.sleep(min(60, 2 ** attempt))
                self._connect()
        raise RuntimeError(f"gave up after {self.retries} reconnects")


def extract_imagenet_c(cfg, subset):
    out_dir = path(cfg, "data_root") / "conditions"
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = subset_keys(subset)
    record = cfg["imagenet_c"]["zenodo_record"]
    log_file = path(cfg, "extraction_log")
    log = pd.read_csv(log_file) if log_file.exists() else pd.DataFrame(columns=["archive", "member", "bytes"])

    for archive, spec in cfg["imagenet_c"]["archives"].items():
        targets = [(c, s) for c in spec["corruptions"] for s in cfg["severities"]]
        if all((out_dir / f"{condition_name(c, s)}.tar").exists() for c, s in targets):
            print(f"{archive}: already extracted, skipping")
            continue
        url = f"https://zenodo.org/api/records/{record}/files/{archive}/content"
        stream = ResumableDownload(url)
        writers = {t: tarfile.open(out_dir / f"{condition_name(*t)}.tar.partial", "w") for t in targets}
        kept = []
        # "r|*" = read sequentially (never stored) and decompress: the Zenodo ".tar" files are gzip-compressed
        with tarfile.open(fileobj=stream, mode="r|*") as tar:
            for member in tqdm(tar, desc=archive, unit=" files"):
                parts = member.name.split("/")  # .../<corruption>/<severity>/<wnid>/<filename>
                if not member.isfile() or len(parts) < 4 or not parts[-3].isdigit():
                    continue
                corruption, severity, wnid, fname = parts[-4], int(parts[-3]), parts[-2], parts[-1]
                key = f"{wnid}/{fname}"
                if (corruption, severity) in writers and key in wanted:
                    data = tar.extractfile(member).read()
                    info = tarfile.TarInfo(key)
                    info.size, info.mtime = len(data), member.mtime
                    writers[(corruption, severity)].addfile(info, io.BytesIO(data))
                    kept.append((archive, member.name, len(data)))
            while stream.read(1 << 20):  # read any tar padding so the MD5 covers the whole file
                pass
        for w in writers.values():
            w.close()
        assert stream.md5.hexdigest() == spec["md5"], f"{archive}: MD5 mismatch, download corrupted"
        for t in targets:
            partial = out_dir / f"{condition_name(*t)}.tar.partial"
            with tarfile.open(partial) as tar:
                names = tar.getnames()
            assert len(names) == len(set(names)) == len(wanted) and set(names) == wanted, f"{t}: wrong file set"
            partial.rename(partial.with_suffix(""))  # ".tar.partial" -> ".tar" marks this condition as done
        log = pd.concat([log[log["archive"] != archive], pd.DataFrame(kept, columns=log.columns)])
        log.to_csv(log_file, index=False)
        print(f"{archive}: MD5 verified, {len(kept):,} files kept")


# ---------------------------------------------------------------- clean images (D1 §6)
def pack_clean_source(src, subset, out_tar):
    """Copy the original (unchanged) validation JPEGs of the subset into one tar, as <wnid>/<filename>.
    src: the Hugging Face parquet folder, a folder of JPEGs (flat, or class sub-folders) or a .tar such as
    ILSVRC2012_img_val.tar."""
    wnid_of = dict(zip(subset["filename"], subset["wnid"]))
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    found = 0
    with tarfile.open(out_tar.with_suffix(".tar.partial"), "w") as out:
        if src.is_dir() and any(src.glob("validation-*.parquet")):
            for fname, wnid, _, data in tqdm(hf_validation_rows(src), total=50_000, desc="clean source"):
                if fname in wnid_of:
                    assert wnid == wnid_of[fname], fname
                    info = tarfile.TarInfo(f"{wnid}/{fname}")
                    info.size = len(data)
                    out.addfile(info, io.BytesIO(data))
                    found += 1
        elif src.is_dir():
            files = {p.name: p for p in src.rglob("ILSVRC2012_val_*.JPEG")}
            for fname, wnid in tqdm(wnid_of.items(), desc="clean source"):
                out.add(files[fname], arcname=f"{wnid}/{fname}")
                found += 1
        else:
            with tarfile.open(src, mode="r|*") as tar:
                for member in tqdm(tar, desc="clean source", unit=" files"):
                    fname = Path(member.name).name
                    if member.isfile() and fname in wnid_of:
                        info = tarfile.TarInfo(f"{wnid_of[fname]}/{fname}")
                        data = tar.extractfile(member).read()
                        info.size = len(data)
                        out.addfile(info, io.BytesIO(data))
                        found += 1
    assert found == len(subset), f"found {found} of {len(subset)} subset images"
    out_tar.with_suffix(".tar.partial").rename(out_tar)


def matched_clean_jpeg(original_jpeg_bytes):
    """Same steps as ImageNet-C's make_imagenet_c.py: torchvision Resize(256) (PIL bilinear) on the
    shorter side, CenterCrop(224), then Image.fromarray(np.uint8(img)).save(quality=85, optimize=True).
    No corruption is applied."""
    img = Image.open(io.BytesIO(original_jpeg_bytes)).convert("RGB")
    img = T.CenterCrop(224)(T.Resize(256, interpolation=T.InterpolationMode.BILINEAR)(img))
    buf = io.BytesIO()
    Image.fromarray(np.uint8(img)).save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()


def make_matched_clean(source_tar, out_tar):
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source_tar) as src, tarfile.open(out_tar.with_suffix(".tar.partial"), "w") as out:
        for member in tqdm(src.getmembers(), desc="matched clean"):
            data = matched_clean_jpeg(src.extractfile(member).read())
            info = tarfile.TarInfo(member.name)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
    out_tar.with_suffix(".tar.partial").rename(out_tar)


# ---------------------------------------------------------------- checks (testing.md checks 3-5, 14-15)
def validate(cfg, subset):
    wanted = subset_keys(subset)
    assert len(subset) == 10_000 and subset.groupby("wnid").size().eq(10).all() and subset["wnid"].nunique() == 1000
    cond_dir = path(cfg, "data_root") / "conditions"
    for corruption, severity in list_conditions(cfg):
        tar_path = cond_dir / f"{condition_name(corruption, severity)}.tar"
        with tarfile.open(tar_path) as tar:
            names = tar.getnames()
            # Member names are <wnid>/<filename> taken from the ImageNet-C folder, so equality with
            # the subset also proves the ImageNet-C class folder matches our ground-truth label.
            assert len(names) == len(set(names)) == 10_000 and set(names) == wanted, tar_path.name
            if corruption == "clean":
                for m in tar.getmembers():
                    assert Image.open(tar.extractfile(m)).size == (224, 224)
        print(f"ok  {tar_path.name}")
    print("all 31 conditions contain exactly the 10,000 subset files")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["labels", "subset", "imagenet_c", "clean_source", "matched_clean", "validate"])
    parser.add_argument("--src", type=Path, help="labels, clean_source: the Hugging Face parquet folder "
                                                 "(clean_source also takes a JPEG folder or .tar)")
    args = parser.parse_args()
    cfg = load_config()
    if args.step == "labels":
        hf_val_labels(args.src, path(cfg, "val_labels_csv"))
        return
    if args.step == "subset":
        build_subset(path(cfg, "val_labels_csv"), path(cfg, "subset_csv"),
                     cfg["subset"]["seed"], cfg["subset"]["images_per_class"])
        return
    subset = pd.read_csv(path(cfg, "subset_csv"))
    cond_dir = path(cfg, "data_root") / "conditions"
    if args.step == "imagenet_c":
        extract_imagenet_c(cfg, subset)
    elif args.step == "clean_source":
        pack_clean_source(args.src, subset, path(cfg, "data_root") / "clean_source.tar")
    elif args.step == "matched_clean":
        make_matched_clean(path(cfg, "data_root") / "clean_source.tar", cond_dir / "clean_0.tar")
    else:
        validate(cfg, subset)


if __name__ == "__main__":
    main()
