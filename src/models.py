"""Load the four frozen torchvision ImageNet-1K checkpoints listed in config.yaml."""
from pathlib import Path

import torchvision

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_model(name, weights_id):
    """name: torchvision constructor (e.g. "resnet50"); weights_id: e.g. "ResNet50_Weights.IMAGENET1K_V1"."""
    enum_name, member = weights_id.split(".")
    weights = getattr(torchvision.models, enum_name)[member]
    model = getattr(torchvision.models, name)(weights=weights)
    model.eval()                  # evaluation mode: BatchNorm/Dropout behave deterministically
    model.requires_grad_(False)   # frozen: inference only, no training or fine-tuning
    return model, weights


def weight_file(weights):
    return Path(weights.url).name  # e.g. "resnet50-0676ba61.pth" (hash suffix included)


def load_models(cfg, device):
    """Return {name: (model, weights)} and check each checkpoint against D1 Table 2."""
    models = {}
    for name, spec in cfg["models"].items():
        model, weights = load_model(name, spec["weights"])
        assert weight_file(weights) == spec["file"], (name, weight_file(weights), spec["file"])
        t = weights.transforms()
        # All four models share the same normalisation, so they can receive identical tensors.
        assert list(t.mean) == IMAGENET_MEAN and list(t.std) == IMAGENET_STD, name
        models[name] = (model.to(device), weights)
    return models
