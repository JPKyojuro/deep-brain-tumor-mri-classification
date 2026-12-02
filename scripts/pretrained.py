"""Shared pieces for the fine-tuned (ImageNet-pretrained) models: used by train_pretrained.py and test.py.

The images are the same ones the baseline CNN sees (common.to_square_gray, D7), then the single
grey channel is replicated to three and normalized with ImageNet mean/std (config.yaml
training.normalization.pretrained).
"""
import timm
import torch
from torchvision import transforms as T

from train import MRIDataset, augmentation_steps

# arch -> timm weights tag. Tags are pinned so "ImageNet" always means the same weights.
ARCHS = {
    "resnet50": "tv_in1k",            # torchvision's original ResNet50 recipe
    "efficientnet_b0": "ra_in1k",
    "convnext_tiny": "fb_in1k",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ToRGB:
    # 1 x H x W tensor -> 3 x H x W. A class (not a lambda) so DataLoader workers can pickle it.

    def __call__(self, x):
        return x.repeat(3, 1, 1)


def build_model(arch, n_classes, pretrained=True, drop_rate=0.0):
    """timm model with a fresh n_classes head. pretrained=False gives random weights (test.py loads a
    checkpoint over them; --random-init in train_pretrained.py uses it as a control)."""
    if arch not in ARCHS:
        raise SystemExit(f"Unknown arch {arch!r}; choose from {sorted(ARCHS)}")
    return timm.create_model(f"{arch}.{ARCHS[arch]}", pretrained=pretrained,
                             num_classes=n_classes, drop_rate=drop_rate)


def head_params(model):
    # The new classification layer (timm: model.get_classifier()). Everything else is the backbone.
    return list(model.get_classifier().parameters())


class PretrainedDataset(MRIDataset):
    """MRIDataset with 3 channels and ImageNet normalization. `norm` = (mean, std) 3-tuples, as saved
    in the checkpoint; default is ImageNet."""

    def __init__(self, cfg, split, classes=None, size=224, train=False, d8=False, norm=None):
        super().__init__(cfg, split, classes=classes, size=size, train=train, d8=d8, norm=None)
        mean, std = norm if norm else (IMAGENET_MEAN, IMAGENET_STD)
        steps = augmentation_steps(cfg, size, d8) if train else []
        self.tf = T.Compose(steps + [T.ToTensor(), ToRGB(), T.Normalize(tuple(mean), tuple(std))])
