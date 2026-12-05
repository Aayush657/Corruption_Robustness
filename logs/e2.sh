for lr in 0.001 0.003 0.01; do python -m src.extension.train --config configs/extension/pilot_lr_resnet50.yaml --group B_standard --seed 0 --lr "$lr"; done
