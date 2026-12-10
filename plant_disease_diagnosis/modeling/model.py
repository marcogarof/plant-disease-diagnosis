"""Model factory, device resolution, and checkpoint helpers."""

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models
from torchvision.models import DenseNet121_Weights, ResNet50_Weights

SUPPORTED_DEVICES = ("auto", "cuda", "mps", "cpu")


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve execution device with priority cuda -> mps -> cpu when set to 'auto'."""
    if requested not in SUPPORTED_DEVICES:
        raise ValueError(f"Unsupported device '{requested}'. Expected one of {SUPPORTED_DEVICES}.")

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device requested but torch.backends.mps.is_available() is False.")
    return torch.device(requested)


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> tuple[nn.Module, str]:
    """Build ResNet50 or DenseNet121 with a classification head for num_classes."""
    if model_name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        weights_tag = "IMAGENET1K_V2" if pretrained else "random_init"
        return model, weights_tag

    if model_name == "densenet121":
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        weights_tag = "IMAGENET1K_V1" if pretrained else "random_init"
        return model, weights_tag

    raise ValueError(f"Unsupported model '{model_name}'. Expected 'resnet50' or 'densenet121'.")


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load model architecture and weights from a saved training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_name = checkpoint["model_name"]
    num_classes = int(checkpoint["num_classes"])

    model, _ = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
