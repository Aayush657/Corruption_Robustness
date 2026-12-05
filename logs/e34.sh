set -e
export P50_DATA_ROOT=/content/p50
D=/content/drive/MyDrive/P50_data
C=configs/extension/full_resnet50.yaml
mkdir -p /content/p50
date; du -sh $D/conditions
cp -n $D/train_subset.tar /content/p50/
cp -rn $D/conditions /content/p50/
ln -sf $D/clean_source.tar /content/p50/clean_source.tar
date; ls /content/p50/conditions | wc -l; df -h /content | tail -1
python -m src.extension.evaluate --config $C --run A
date
for g in B_standard C_corruption_aware; do python -m src.extension.train --config $C --group $g --seed 0; python -m src.extension.evaluate --config $C --run experiments/resnet50/$g/seed_0; date; done
echo ALL_DONE
