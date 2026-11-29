"""Checks of the data pipeline on small synthetic data (no ImageNet needed).
Run from the repository root:  python -m pytest -q
The model smoke test downloads ~650 MB of torchvision weights, so it only runs when P50_SMOKE=1."""
import hashlib
import io
import os
import tarfile
import time
import urllib.request

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import prepare_dataset as prep


def fake_labels(tmp_path):
    rows = [(f"ILSVRC2012_val_{c * 50 + i + 1:08d}.JPEG", f"n{c:08d}") for c in range(1000) for i in range(50)]
    csv = tmp_path / "val_labels.csv"
    pd.DataFrame(rows, columns=["filename", "wnid"]).sample(frac=1, random_state=0).to_csv(csv, index=False)
    return csv


def test_subset_is_fixed_and_balanced(tmp_path):
    labels = fake_labels(tmp_path)
    prep.build_subset(labels, tmp_path / "a.csv", seed=0, per_class=10)
    prep.build_subset(labels, tmp_path / "b.csv", seed=0, per_class=10)
    a = pd.read_csv(tmp_path / "a.csv")
    assert a.equals(pd.read_csv(tmp_path / "b.csv"))                 # same seed -> same subset
    assert len(a) == 10_000 and a.groupby("wnid").size().eq(10).all()  # checks 3 and 4
    assert (a["label"] == a["wnid"].str[1:].astype(int)).all()         # label = sorted WordNet-ID index
    prep.build_subset(labels, tmp_path / "c.csv", seed=1, per_class=10)
    assert not a.equals(pd.read_csv(tmp_path / "c.csv"))              # the seed matters


def fake_hf_parquet(tmp_path, label_shift=0, bad_name=False):
    """Two parquet files shaped like Hugging Face's ILSVRC/imagenet-1k validation split.
    Each image's 'bytes' are its HF name, so we can check the right image lands in the right place."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    classes = np.random.default_rng(0).permutation(np.repeat(np.arange(1000), 50))
    names = [f"ILSVRC2012_val_{i + 1:08d}_n{c:08d}.JPEG" for i, c in enumerate(classes)]
    if bad_name:
        names[123] = "ILSVRC2012_val_00000124.JPEG"  # WordNet ID missing
    labels = (classes + label_shift) % 1000
    folder = tmp_path / "hf"
    folder.mkdir(parents=True)
    for part in range(2):
        rows = slice(part * 25_000, (part + 1) * 25_000)
        image = pa.StructArray.from_arrays([pa.array([n.encode() for n in names[rows]], pa.binary()),
                                            pa.array(names[rows])], names=["bytes", "path"])
        pq.write_table(pa.table({"image": image, "label": pa.array(labels[rows], pa.int64())}),
                       folder / f"validation-{part:05d}-of-00002.parquet")
    return folder


def test_hugging_face_labels_subset_and_clean_source(tmp_path):
    folder = fake_hf_parquet(tmp_path)
    prep.hf_val_labels(folder, tmp_path / "val_labels.csv")
    labels = pd.read_csv(tmp_path / "val_labels.csv")
    assert len(labels) == 50_000 and labels["filename"].str.fullmatch(r"ILSVRC2012_val_\d{8}\.JPEG").all()
    assert labels.set_index("filename").loc["ILSVRC2012_val_00000001.JPEG", "wnid"] == pd.read_parquet(
        folder / "validation-00000-of-00002.parquet")["image"][0]["path"][-14:-5]  # wnid from the HF name
    prep.build_subset(tmp_path / "val_labels.csv", tmp_path / "subset.csv", seed=0, per_class=10)
    subset = pd.read_csv(tmp_path / "subset.csv")
    prep.pack_clean_source(folder, subset, tmp_path / "clean_source.tar")
    with tarfile.open(tmp_path / "clean_source.tar") as tar:
        assert set(tar.getnames()) == prep.subset_keys(subset)
        member = tar.getmembers()[0]
        wnid, fname = member.name.split("/")
        assert tar.extractfile(member).read().decode() == fname.replace(".JPEG", f"_{wnid}.JPEG")  # same image


def test_hugging_face_label_mismatch_and_bad_name_stop(tmp_path):
    with pytest.raises(AssertionError, match="label mismatch"):
        prep.hf_val_labels(fake_hf_parquet(tmp_path / "a", label_shift=1), tmp_path / "a.csv")
    with pytest.raises(ValueError, match="unexpected image name"):
        prep.hf_val_labels(fake_hf_parquet(tmp_path / "b", bad_name=True), tmp_path / "b.csv")


def jpeg_bytes(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_matched_clean_is_224_jpeg_with_imagenet_c_geometry():
    rng = np.random.default_rng(0)
    original = rng.integers(0, 256, (375, 500, 3), dtype=np.uint8)  # landscape image
    out = Image.open(io.BytesIO(prep.matched_clean_jpeg(jpeg_bytes(original))))
    assert out.format == "JPEG" and out.size == (224, 224) and out.mode == "RGB"  # check 15
    # Same geometry as make_imagenet_c.py: shorter side -> 256 (bilinear), centre crop 224.
    src = Image.open(io.BytesIO(jpeg_bytes(original))).convert("RGB")
    ref = src.resize((int(256 * 500 / 375), 256), Image.BILINEAR)
    left, top = round((ref.width - 224) / 2), round((ref.height - 224) / 2)
    ref = np.asarray(ref.crop((left, top, left + 224, top + 224)), dtype=float)
    assert np.abs(np.asarray(out, dtype=float) - ref).mean() < 12  # only JPEG q85 error remains
    grey = prep.matched_clean_jpeg(jpeg_bytes(original[:, :, 0]))
    assert Image.open(io.BytesIO(grey)).mode == "RGB"               # greyscale files become RGB


def test_download_resumes_after_early_close(monkeypatch):
    blob = os.urandom(300_000)
    starts = []

    class FakeResponse:
        def __init__(self, start, end):
            self.buf, self.status = io.BytesIO(blob[start:end]), (206 if start else 200)
            self.headers = {"Content-Length": str(len(blob) - start)}

        def read(self, n=-1):
            return self.buf.read(n)

    def fake_urlopen(request, timeout):
        rng = request.headers.get("Range")
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        starts.append(start)
        return FakeResponse(start, 100_000 if start == 0 else len(blob))  # first connection dies at 100 kB

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    stream = prep.ResumableDownload("https://example.org/file.tar")
    data = b"".join(iter(lambda: stream.read(65_536), b""))
    assert data == blob and starts == [0, 100_000]
    assert stream.md5.hexdigest() == hashlib.md5(blob).hexdigest()


def test_extraction_keeps_only_subset_files(tmp_path, monkeypatch):
    subset = pd.DataFrame({"filename": ["ILSVRC2012_val_00000001.JPEG", "ILSVRC2012_val_00000007.JPEG"],
                           "wnid": ["n00000001", "n00000002"], "label": [0, 1]})
    # A fake archive laid out like ImageNet-C: <corruption>/<severity>/<wnid>/<file>,
    # gzip-compressed like the real Zenodo files (their names end in .tar, but they start with gzip bytes 1f 8b)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for corruption in ["defocus_blur", "glass_blur"]:               # glass_blur is not in our study
            for severity in [1, 2]:
                for wnid, fname in [("n00000001", "ILSVRC2012_val_00000001.JPEG"),
                                    ("n00000002", "ILSVRC2012_val_00000007.JPEG"),
                                    ("n00000002", "ILSVRC2012_val_00000009.JPEG")]:  # last one: not in subset
                    data = f"{corruption}{severity}{fname}".encode()
                    info = tarfile.TarInfo(f"blur/{corruption}/{severity}/{wnid}/{fname}")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
    archive = buf.getvalue()

    class FakeDownload(io.BytesIO):  # like the real class: the MD5 covers exactly the bytes read
        def __init__(self, url):
            super().__init__(archive)
            self.md5 = hashlib.md5()

        def read(self, size=-1):
            data = super().read(size)
            self.md5.update(data)
            return data

    monkeypatch.setattr(prep, "ResumableDownload", FakeDownload)
    cfg = {"paths": {"data_root": str(tmp_path), "extraction_log": str(tmp_path / "log.csv.gz")},
           "imagenet_c": {"zenodo_record": 0, "archives": {"blur.tar": {"md5": hashlib.md5(archive).hexdigest(),
                                                                         "corruptions": ["defocus_blur"]}}},
           "severities": [1, 2]}
    prep.extract_imagenet_c(cfg, subset)
    for severity in [1, 2]:
        with tarfile.open(tmp_path / "conditions" / f"defocus_blur_{severity}.tar") as tar:
            assert sorted(tar.getnames()) == ["n00000001/ILSVRC2012_val_00000001.JPEG",
                                              "n00000002/ILSVRC2012_val_00000007.JPEG"]
            assert tar.extractfile("n00000001/ILSVRC2012_val_00000001.JPEG").read() == \
                f"defocus_blur{severity}ILSVRC2012_val_00000001.JPEG".encode()
    log = pd.read_csv(tmp_path / "log.csv.gz")
    assert len(log) == 4 and log["member"].str.contains("defocus_blur").all()

    # a wrong checksum must stop the extraction
    cfg["imagenet_c"]["archives"]["blur.tar"]["md5"] = "0" * 32
    for f in (tmp_path / "conditions").glob("*.tar"):
        f.unlink()
    with pytest.raises(AssertionError, match="MD5"):
        prep.extract_imagenet_c(cfg, subset)


@pytest.mark.skipif(os.environ.get("P50_SMOKE") != "1", reason="downloads ~650 MB of weights; set P50_SMOKE=1")
def test_inference_smoke_cpu(tmp_path):
    """Checks 1-2 and 6-7 on 6 synthetic images x 2 conditions, on CPU."""
    import torch

    from src.common import load_config, list_conditions
    from src.inference import run_all
    from src.metrics import load_correctness
    from src.models import load_models

    rng = np.random.default_rng(0)
    subset = pd.DataFrame({"filename": [f"ILSVRC2012_val_{i:08d}.JPEG" for i in range(1, 7)],
                           "wnid": [f"n{i:08d}" for i in range(6)], "label": list(range(6))})
    cfg = load_config()
    cfg["corruptions"], cfg["severities"] = {"gaussian_noise": "noise"}, [1]
    cfg["paths"].update(data_root=str(tmp_path), predictions_dir=str(tmp_path / "pred"))
    (tmp_path / "conditions").mkdir()
    for name in ["clean_0", "gaussian_noise_1"]:
        with tarfile.open(tmp_path / "conditions" / f"{name}.tar", "w") as tar:
            for key in subset["wnid"] + "/" + subset["filename"]:
                data = jpeg_bytes(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
                info = tarfile.TarInfo(key)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    device = torch.device("cpu")
    models = load_models(cfg, device)                       # check 1: all four load, weight files match
    for model, _ in models.values():                        # check 2: 1,000 outputs
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 1000)
    run_all(cfg, subset, models, device)
    pred_dir = tmp_path / "pred"
    df = pd.read_csv(pred_dir / "clean_0.csv")
    assert len(df) == 4 * 6 and df.groupby("model").size().eq(6).all()
    assert df["pred_label"].between(0, 999).all()
    correct = load_correctness(pred_dir, list(cfg["models"]), list_conditions(cfg), subset)
    assert correct.shape == (4, 2, 6)
    manifest = (pred_dir / "MANIFEST.sha256").read_text().split("\n")
    assert len([m for m in manifest if m]) == 2
    run_all(cfg, subset, models, device)                    # resumes: nothing recomputed
