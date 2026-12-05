# Training subset (extension)

`train_subset.csv` was made by `python -m src.extension.data prepare` on Colab on 2026-11-30
(`notebooks/extension_colab.ipynb`, step E1): 55,000 rows (50,000 train + 5,000 dev), SHA-256 `b0837a33…` — the value
recorded in every training run's `metadata.json`. It lists file names only (no images):

| Column | Meaning |
|---|---|
| `filename` | ImageNet **training**-split file name, e.g. `n01440764_10026.JPEG` |
| `wnid`, `label` | WordNet ID and class index (sorted WordNet-ID order, as in `data/subset/`) |
| `split` | `train` (50 per class) or `dev` (5 per class); seeded split, `split_seed = 0` |
| `sha256` | SHA-256 of the original image bytes (used for the byte-duplicate leakage check) |

The images themselves go to `<data_root>/train_subset.tar` (never committed; ImageNet terms forbid redistribution).
Source: Hugging Face `ILSVRC/imagenet-1k`, the same pinned revision as the validation images in `config.yaml`.
**No file in this subset may appear in `data/subset/val_labels.csv` or `subset_10k.csv`; the code checks this.**
