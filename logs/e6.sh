set -e
# E6 (D seed 0, with accum_steps 2 after the 2026-12-03 out-of-memory crash), then the final E7. Resumable.
export P50_DATA_ROOT=/content/p50
C=configs/extension/full_resnet50.yaml
date; nvidia-smi -L
python -m src.extension.train --config $C --group D_augmix --seed 0
python -m src.extension.evaluate --config $C --run experiments/resnet50/D_augmix/seed_0
date; echo E6_DONE
python -m src.extension.analysis training --config $C
python -m src.extension.figures training --config $C
python -m src.extension.gradcam --config $C
date; echo ALL_DONE
