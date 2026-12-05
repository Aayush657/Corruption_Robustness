# Reproducibility — extension

The original study's reproducibility guide (`reproducibility.md`) is unchanged and still applies. This file covers the
extension only.

## Four levels
| Level | Needs | Command | Time (measured) |
|---|---|---|---|
| 1. Original results | CPU | `bash run_all.sh` | ~6 s |
| 2. Extension analyses that use only the saved original predictions | CPU | `python -m src.extension.analysis baseline` then `python -m src.extension.figures baseline` | ~19 s + ~5 s |
| 3. Extension pipeline check | CPU | `python -m src.extension.synthetic_pilot` | ~4 min (synthetic data; numbers meaningless) |
| 4. Training analysis from the saved predictions | CPU | `python -m src.extension.analysis training --config configs/extension/full_resnet50.yaml`, then `figures training` (same flag) and `gradcam` (needs the checkpoints and images) | ~3 min on a Colab CPU, incl. Grad-CAM |
| 5. Training extension from scratch | GPU + ImageNet train access | `notebooks/extension_colab.ipynb`, steps E1–E7 | per 6-epoch run on a T4: B ~31 min, C ~45 min, D ~85 min; evaluation ~10 min |

Plus: `python -m pytest -q` (all tests) and `streamlit run dashboard/app.py` (dashboard).

**Kaggle fallback** (used for Group D when Colab's free GPU ran out): from a Colab CPU runtime with Drive mounted,
`python kaggle/ext_colab.py upload <kaggle-user>` (private dataset: data + code + MD5 list), `push <kaggle-user>` (runs
`kaggle/ext_run_on_kaggle.py` on a Kaggle T4), then `fetch <kaggle-user>`. The Kaggle account must be phone-verified, or
the run gets no GPU. Kaggle checks every uploaded file's MD5 against the Drive copy before training.

## Environment
```
python -m venv <venv>            # Python 3.11
<venv>/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
<venv>/python -m pip install -r requirements-extension.txt
```
On Colab keep the preinstalled CUDA torch (as for the original run); every training run writes Python, torch,
torchvision, CUDA and GPU name into its `metadata.json`.

## What pins each result
| Item | How it is pinned |
|---|---|
| Evaluation data | the original 10,000-image subset and 31 condition files (unchanged; MD5/SHA-256 as in the original) |
| Training data | HF `ILSVRC/imagenet-1k` at the revision in `config.yaml`; `data/train_subset/train_subset.csv` lists every file + SHA-256; its own SHA-256 is stored in each run's `metadata.json` |
| Holdout split | `configs/extension/holdout_split.yaml` (frozen 2026-11-30) |
| Settings | one YAML per experiment in `configs/extension/`; each run saves its resolved settings and a fingerprint (`config.yaml` in the run folder); a run refuses to resume with different settings |
| Starting weights | torchvision `ResNet50_Weights.IMAGENET1K_V1`, file `resnet50-0676ba61.pth` recorded per run |
| Trained weights | `checkpoints/final.pt`, SHA-256 in `metadata.json`; the evaluator refuses a checkpoint whose hash differs |
| Code version | git commit and a "dirty" flag in every `metadata.json` |
| Randomness | seeds in the config; each augmented sample depends only on (seed, epoch, index), so it does not depend on the number of data-loader workers; shuffling uses a generator seeded by (seed, epoch) |
| Predictions | one gzip CSV per condition (schema v2) + `MANIFEST.sha256` of the decompressed bytes, checkable with the original `reproduce.check_manifest` |
| Statistics | bootstrap B = 2,000, seed 3 (extension) — the original seed-1 samples are not reused |

## Determinism, honestly
- CPU: an interrupted-and-resumed training run ends with weights identical (within 1e-6) to an uninterrupted one
  (`test_interrupted_training_resumes_to_identical_weights`).
- GPU: cuDNN kernels and FP16 autocast are not bit-deterministic; re-running a GPU training run gives a slightly
  different model. That is why seeds are repeated and the saved predictions (with checksums), not re-runs, are the
  reference for every reported number — the same policy as the original study.

## What is not in the repository
Images (ImageNet terms), training checkpoints (`*.pt`, git-ignored), tokens. Run folders keep their small text files
(`config.yaml`, `metrics.csv`, `metadata.json`, `log.txt`), which can be committed.
