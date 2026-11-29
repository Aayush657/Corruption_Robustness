# Reproducibility

## Two levels of reproduction
1. **Results from saved predictions (anyone, CPU only, about a minute):** `python reproduce.py` checks every file in
   `predictions/` against `predictions/MANIFEST.sha256`, then rebuilds every table (`results/tables/`,
   `results/summary.json`) and figure (`results/graphs/`). No images or GPU needed.
2. **Everything from the raw data (needs ImageNet access, about 4–5 hours on Colab):** run
   `notebooks/colab_run.ipynb` from top to bottom. Each step skips work that is already finished.

## Fixed inputs
| Input | How it is pinned |
|---|---|
| ImageNet validation images and labels | Hugging Face `ILSVRC/imagenet-1k`, commit in `config.yaml` (`imagenet_val.hf_revision`); gated, needs your own accepted terms and token |
| Subset | `data/subset/subset_10k.csv` (committed); rebuilt identically from seed 0 |
| ImageNet-C | Zenodo record 2235448; the MD5 of each archive in `config.yaml` is checked while streaming; every file used is listed in `data/subset/extraction_log.csv.gz` |
| Weights | torchvision `IMAGENET1K_V1`; the weight file names (with hash) are asserted at load time |
| Bootstrap | B = 2,000, seed 1 (`config.yaml`) |
| Analysis rules | A1–A16 in `documentation/methodology.md`, frozen before the full run |

## Software
- Local development and tests: Python 3.11, versions in `requirements.txt`.
- Colab run: Colab's preinstalled packages (Python 3.13 at the first run); the exact versions, CUDA and GPU of the
  full run are written to `results/environment.txt` by notebook step 7.

## Determinism
- Subset selection, bootstrap and all analysis are deterministic (fixed seeds, no threading effects).
- Inference uses frozen models in evaluation mode. GPU and CPU arithmetic can differ in the last bits, which could
  change an argmax only when two class scores are almost exactly equal. The saved predictions (with checksums) are
  therefore the reference: all reported numbers are computed from them, not from a re-run.

## Not in the repository
ImageNet images (licence), ImageNet-C images (about 50 GB source), weight files (downloaded by torchvision), and any
token. See `data/README.md` for how to obtain the data.
