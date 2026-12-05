set -e
# E5 (seeds 1, 2 for B and C), E7 analysis on what exists, E6 (D seed 0), E7 again. Resumable: rerun this file after a disconnect.
while [ -f logs/e34.pid ] && kill -0 $(cat logs/e34.pid) 2>/dev/null; do sleep 60; done
grep -q ALL_DONE logs/e34.log
export P50_DATA_ROOT=/content/p50
D=/content/drive/MyDrive/P50_data
C=configs/extension/full_resnet50.yaml
mkdir -p /content/p50
cp -n $D/train_subset.tar /content/p50/
cp -rn $D/conditions /content/p50/
ln -sf $D/clean_source.tar /content/p50/clean_source.tar
date; ls /content/p50/conditions | wc -l
for s in 1 2; do for g in B_standard C_corruption_aware; do python -m src.extension.train --config $C --group $g --seed $s; python -m src.extension.evaluate --config $C --run experiments/resnet50/$g/seed_$s; date; done; done
echo E5_DONE
python -m src.extension.analysis training --config $C
python -m src.extension.figures training --config $C
echo E7_BC_DONE
python -m src.extension.train --config $C --group D_augmix --seed 0
python -m src.extension.evaluate --config $C --run experiments/resnet50/D_augmix/seed_0
date; echo E6_DONE
python -m src.extension.analysis training --config $C
python -m src.extension.figures training --config $C
python -m src.extension.gradcam --config $C
date; echo ALL_DONE
