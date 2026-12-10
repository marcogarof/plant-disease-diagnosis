"""Inference and metrics shared by fine-tuning and external evaluation."""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.inference_mode()
def predict_logits(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, targets = [], []
    for images, labels in loader:
        logits.append(model(images.to(device)).float().cpu().numpy())
        targets.append(labels.numpy())
    return np.concatenate(logits), np.concatenate(targets)


def field_metrics(logits: np.ndarray, y: np.ndarray, common: list[int]) -> dict[str, float]:
    """Metrics with predictions restricted to the classes the field dataset has."""
    classes = np.array(common)
    order = np.argsort(-logits[:, classes], axis=1)
    pred = classes[order[:, 0]]
    present = np.unique(y)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "top3_accuracy": float((classes[order[:, :3]] == y[:, None]).any(axis=1).mean()),
        "accuracy_all_classes": float((logits.argmax(axis=1) == y).mean()),
    }


def source_metrics(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """PlantVillage metrics over all classes."""
    pred = logits.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }
