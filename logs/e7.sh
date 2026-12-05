set -e
C=configs/extension/full_resnet50.yaml
date
python -m src.extension.analysis training --config $C
python -m src.extension.figures training --config $C
python -m src.extension.gradcam --config $C
date; echo ALL_DONE
