"""Extension: training augmentation, training-subset preparation and leakage checks (synthetic data only)."""
import io
import tarfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.extension import augment as aug
from src.extension import data


def pil(seed=0, size=256):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size + 40, 3), dtype=np.uint8))


def test_standard_and_dev_transform_shapes():
    rng = np.random.default_rng(0)
    for group in ({"augment": "standard"}, {"augment": "corruption", "p": 1.0, "severities": [5]}):
        x = aug.make_train_transform(group, ["gaussian_noise", "defocus_blur"])(pil(), rng)
        assert x.shape == (3, 224, 224) and torch.isfinite(x).all()
    assert aug.dev_transform(pil()).shape == (3, 224, 224)
    with pytest.raises(ValueError):
        aug.make_train_transform({"augment": "colour_jitter"}, [])


def test_corruption_probability_and_range():
    img = pil(1, 224).crop((0, 0, 224, 224))
    names = ["gaussian_noise", "defocus_blur"]
    same = aug.corrupt_training_image(img, names, 0.0, [1, 2, 3, 4, 5], np.random.default_rng(0))
    assert same is img                                   # p = 0: never corrupted
    out = aug.corrupt_training_image(img, names, 1.0, [5], np.random.default_rng(0))
    a = np.asarray(out)
    assert out.size == img.size and a.dtype == np.uint8 and a.min() >= 0 and a.max() <= 255
    assert np.abs(a.astype(int) - np.asarray(img).astype(int)).mean() > 5  # severity 5 changes the image a lot
    rates = [aug.corrupt_training_image(img, names, 0.5, [1], np.random.default_rng(s)) is not img for s in range(400)]
    assert 0.4 < np.mean(rates) < 0.6                     # p = 0.5 corrupts about half of the samples


def test_augmix_ops_and_views():
    assert set(aug.AUGMIX_OPS) == {"autocontrast", "equalize", "posterize", "rotate", "solarize",
                                   "shear_x", "shear_y", "translate_x", "translate_y"}  # no ImageNet-C overlap ops
    img = pil(2, 224).crop((0, 0, 224, 224))
    rng = np.random.default_rng(0)
    for op in aug.AUGMIX_OPS.values():
        out = op(img, 3, rng)
        assert out.size == (224, 224) and out.mode == "RGB"
    views = aug.make_train_transform({"augment": "augmix", "width": 3, "depth": -1, "severity": 1, "alpha": 1.0},
                                     [])(pil(), rng)
    assert len(views) == 3 and all(v.shape == (3, 224, 224) for v in views)
    assert not torch.equal(views[1], views[2])            # two independent AugMix views
    # same generator state -> same AugMix image (reproducible)
    a = aug.augmix(img, np.random.default_rng(5))
    b = aug.augmix(img, np.random.default_rng(5))
    assert torch.equal(a, b)


def fake_rows(wnids, per_class, extra_after=0, rng=None):
    """(filename, wnid, label, jpeg) rows with classes interleaved, like shuffled training shards."""
    rng = rng or np.random.default_rng(0)
    for i in range(per_class + extra_after):
        for label, w in enumerate(wnids):
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)).save(buf, "JPEG")
            yield f"{w}_{i + 1}.JPEG", w, label, buf.getvalue()


WNIDS = ["n01440764", "n01443537", "n01484850"]


def test_build_train_subset_split_resize_and_early_stop(tmp_path):
    consumed = []

    def rows():
        for r in fake_rows(WNIDS, 5, extra_after=20):
            consumed.append(r[0])
            yield r

    t = data.build_train_subset(rows(), WNIDS, tmp_path / "t.tar", tmp_path / "t.csv", 5, 2, split_seed=0)
    assert len(t) == 15 and t.groupby("wnid").size().eq(5).all()
    assert t.groupby("wnid")["split"].apply(lambda s: (s == "dev").sum()).eq(2).all()
    assert len(consumed) == 15                            # stopped as soon as every class was full
    assert (t["label"] == t["wnid"].map({w: i for i, w in enumerate(WNIDS)})).all()
    with tarfile.open(tmp_path / "t.tar") as tar:
        img = Image.open(tar.extractfile(f"{t['wnid'][0]}/{t['filename'][0]}"))
        assert min(img.size) == 256                       # shorter side resized to 256
    t2 = data.build_train_subset(fake_rows(WNIDS, 5), WNIDS, tmp_path / "u.tar", tmp_path / "u.csv", 5, 2, split_seed=0)
    assert t.drop(columns="sha256").equals(t2.drop(columns="sha256"))  # same seed -> same train/dev split
    # an image byte-identical to an evaluation image is skipped and the class still gets 5 images
    leaked = t[t["filename"] == f"{WNIDS[1]}_2.JPEG"]["sha256"].iloc[0]
    t3 = data.build_train_subset(fake_rows(WNIDS, 5, extra_after=2), WNIDS, tmp_path / "v.tar", tmp_path / "v.csv", 5, 2,
                                 split_seed=0, exclude_sha256={leaked})
    assert len(t3) == 15 and leaked not in set(t3["sha256"])
    assert f"{WNIDS[1]}_6.JPEG" in set(t3["filename"]) and f"{WNIDS[0]}_6.JPEG" not in set(t3["filename"])


def test_build_train_subset_rejects_bad_labels_and_missing_classes(tmp_path):
    bad = ((f, w, (l + 1) % 3, b) for f, w, l, b in fake_rows(WNIDS, 2))
    with pytest.raises(AssertionError, match="label mismatch"):
        data.build_train_subset(bad, WNIDS, tmp_path / "a.tar", tmp_path / "a.csv", 2, 1, 0)
    with pytest.raises(AssertionError, match="fewer than"):
        data.build_train_subset(fake_rows(WNIDS[:2], 2), WNIDS, tmp_path / "b.tar", tmp_path / "b.csv", 2, 1, 0)


def test_leakage_checks(tmp_path):
    t = pd.DataFrame({"filename": ["n01440764_1.JPEG", "n01440764_2.JPEG"], "wnid": ["n01440764"] * 2,
                      "label": [0, 0], "split": ["train", "dev"], "sha256": ["a", "b"]})
    val = tmp_path / "val.csv"
    pd.DataFrame({"filename": ["ILSVRC2012_val_00000001.JPEG"], "wnid": ["n01440764"]}).to_csv(val, index=False)
    assert data.check_no_leakage(t, val, tmp_path / "missing.csv")
    with pytest.raises(AssertionError, match="TRAIN image"):  # a validation image smuggled into training
        data.check_no_leakage(pd.concat([t, t.assign(filename="ILSVRC2012_val_00000001.JPEG").head(1)]), val, val)
    pd.DataFrame({"filename": ["n01440764_2.JPEG"], "wnid": ["n01440764"]}).to_csv(val, index=False)
    with pytest.raises(AssertionError, match="also appear"):
        data.check_no_leakage(t, val, val)
    with pytest.raises(AssertionError, match="disagree"):
        data.check_no_leakage(t.assign(wnid="n01443537"), tmp_path / "x.csv", tmp_path / "y.csv")


def test_byte_duplicate_check(tmp_path):
    blob = b"same-bytes"
    with tarfile.open(tmp_path / "clean_source.tar", "w") as tar:
        info = tarfile.TarInfo("n01440764/ILSVRC2012_val_00000001.JPEG")
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
    import hashlib
    t = pd.DataFrame({"sha256": [hashlib.sha256(b"other").hexdigest()]})
    assert data.check_no_byte_duplicates(t, tmp_path / "clean_source.tar")
    with pytest.raises(AssertionError, match="byte-identical"):
        data.check_no_byte_duplicates(t.assign(sha256=hashlib.sha256(blob).hexdigest()), tmp_path / "clean_source.tar")


def test_hf_train_rows_checks_names(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def write(names, file):
        image = pa.StructArray.from_arrays([pa.array([b"x"] * len(names), pa.binary()), pa.array(names)],
                                           names=["bytes", "path"])
        pq.write_table(pa.table({"image": image, "label": pa.array([0] * len(names), pa.int64())}), file)

    write(["n01440764_10026.JPEG", "train/n01440764_2.JPEG", "n01440764_53652_n01440764.JPEG"], tmp_path / "ok.parquet")
    assert [r[:3] for r in data.hf_train_rows(tmp_path / "ok.parquet")] == [
        ("n01440764_10026.JPEG", "n01440764", 0), ("n01440764_2.JPEG", "n01440764", 0),
        ("n01440764_53652.JPEG", "n01440764", 0)]  # Hugging Face form -> canonical name
    for i, bad in enumerate(["ILSVRC2012_val_00000001_n01440764.JPEG", "n01440764_53652_n01443537.JPEG"]):
        write([bad], tmp_path / f"bad{i}.parquet")  # a validation image; a suffix naming another class
        with pytest.raises(ValueError, match="unexpected training image name"):
            list(data.hf_train_rows(tmp_path / f"bad{i}.parquet"))


def test_tar_dataset_is_reproducible_per_sample(tmp_path):
    t = data.build_train_subset(fake_rows(WNIDS, 4), WNIDS, tmp_path / "t.tar", tmp_path / "t.csv", 4, 1, 0)
    transform = aug.make_train_transform({"augment": "corruption", "p": 0.5, "severities": [1, 2, 3, 4, 5]},
                                         ["gaussian_noise", "defocus_blur"])
    ds = data.TarImages(tmp_path / "t.tar", t, transform, seed=7)
    x1, y1 = ds[3]
    torch.manual_seed(123)                                # the global RNG must not matter ...
    x2, y2 = ds[3]
    assert torch.equal(x1, x2) and y1 == y2 == t["label"].iloc[3]
    ds.set_epoch(1)
    assert not torch.equal(ds[3][0], x1)                  # ... but the epoch does
    with pytest.raises(AssertionError, match="missing"):
        data.TarImages(tmp_path / "t.tar", t.assign(filename="n01440764_999.JPEG"), transform)
