# Data

No images are stored in this repository. ImageNet's terms of access do not allow redistribution,
and ImageNet-C is about 50 GB. Only small text files are committed, in `data/subset/`:

| File | What it is |
|---|---|
| `val_labels.csv` | All 50,000 ImageNet validation file names with their WordNet ID (input to the subset step) |
| `subset_10k.csv` | The fixed subset: 10 images per class, columns `filename, wnid, label` |
| `wnid_to_index.csv` | WordNet ID -> class index (sorted WordNet-ID order, the torchvision convention) |
| `extraction_log.csv.gz` | Every ImageNet-C file used: source archive, path inside the archive, size |

## Where the images come from

1. **Clean images and labels: ImageNet-1K (ILSVRC 2012) validation set, from Hugging Face**
   (`ILSVRC/imagenet-1k`, 14 files `data/validation-*.parquet`, 6.69 GB, pinned to the commit in
   `config.yaml`). The dataset is gated: you must accept the ImageNet terms of access on its page
   yourself and use your own read token. `prepare_dataset labels` reads each image's file name
   (`ILSVRC2012_val_00000001_n01751748.JPEG` = original name + WordNet ID), checks it against HF's
   integer label, and writes `val_labels.csv`. Only the 10,000 subset images are kept afterwards.
2. **Corrupted images: the official ImageNet-C JPEG release** on Zenodo,
   https://zenodo.org/records/2235448 (licence CC-BY-4.0). We download four archives and keep
   only the 10,000 subset files of the six corruptions we study:

| Archive | Size | MD5 (from Zenodo) | Used for |
|---|---|---|---|
| blur.tar | 7.11 GB | 2d8e81fdd8e07fef67b9334fa635e45c | defocus blur, motion blur |
| digital.tar | 7.76 GB | 89157860d7b10d5797849337ca2e5c03 | contrast, JPEG compression |
| weather.tar | 12.80 GB | 33ffea4db4d93fe4a428c40a6ce0c25d | brightness |
| noise.tar | 22.57 GB | e80562d7f6c3f8834afb1ecf27252745 | Gaussian noise |

Despite the `.tar` names, all four archives are gzip-compressed (they start with the gzip bytes `1f 8b`).
They are read and decompressed as a stream and never stored in full; the MD5 of the compressed file is checked while reading.

## Layout of the large-data folder (`data/large/` locally, a Google Drive folder on Colab)

```
<data_root>/
  clean_source.tar          # the 10,000 original validation JPEGs (unchanged bytes)
  conditions/
    clean_0.tar             # matched clean: resize 256, centre crop 224, JPEG quality 85
    gaussian_noise_1.tar    # ... one tar per condition, 31 in total, each with 10,000 JPEGs
    ...
    jpeg_compression_5.tar
```

Each condition is one tar file because Google Drive is very slow with hundreds of thousands of
small files. Inside every tar, files are named `<wnid>/<filename>`, exactly as in ImageNet-C.
