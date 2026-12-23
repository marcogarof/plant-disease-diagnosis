import random

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from plant_disease_diagnosis.modeling.data import (
    PlantVillageDataset,
    build_transforms,
    compute_class_weights,
    stratified_subset,
)
from plant_disease_diagnosis.modeling.evaluate import compute_classification_metrics
from plant_disease_diagnosis.modeling.model import (
    build_model,
    load_model_from_checkpoint,
    resolve_device,
)
from plant_disease_diagnosis.modeling.select import _pick_best, _update_model_param
from plant_disease_diagnosis.modeling.train import set_seed


def test_compute_classification_metrics_on_imbalanced_predictions():
    labels_map = {0: "alpha", 1: "beta", 2: "gamma"}
    y_true = np.array([0, 0, 0, 0, 1, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 0])

    metrics, per_class, confusion = compute_classification_metrics(y_true, y_pred, labels_map)

    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["macro_f1"] == pytest.approx((0.75 + 2 / 3 + 0.0) / 3)
    assert metrics["weighted_f1"] == pytest.approx((4 * 0.75 + 2 / 3) / 6)

    assert per_class["class_name"].tolist() == ["alpha", "beta", "gamma"]
    assert per_class["support"].tolist() == [4, 1, 1]
    assert per_class.loc[0, "f1_score"] == pytest.approx(0.75)
    assert per_class.loc[1, "f1_score"] == pytest.approx(2 / 3)
    assert per_class.loc[2, "f1_score"] == 0.0

    assert confusion.tolist() == [[3, 1, 0], [0, 1, 0], [1, 0, 0]]


def test_compute_classification_metrics_with_perfect_predictions():
    labels_map = {0: "alpha", 1: "beta"}
    y_true = np.array([0, 0, 1, 1])
    y_pred = y_true.copy()

    metrics, per_class, confusion = compute_classification_metrics(y_true, y_pred, labels_map)

    assert metrics == {"accuracy": 1.0, "macro_f1": 1.0, "weighted_f1": 1.0}
    assert per_class["support"].tolist() == [2, 2]
    assert confusion.tolist() == [[2, 0], [0, 2]]


def test_eval_transform_outputs_a_deterministic_224_tensor():
    image = Image.new("RGB", (300, 200), (40, 80, 120))
    transform = build_transforms("densenet121", is_train=False)

    first = transform(image)
    second = transform(image)

    assert first.shape == (3, 224, 224)
    assert first.dtype == torch.float32
    assert torch.equal(first, second)


def test_train_transform_outputs_a_finite_224_tensor():
    image = Image.new("RGB", (300, 200), (40, 80, 120))
    transform = build_transforms("resnet50", is_train=True)

    transformed = transform(image)

    assert transformed.shape == (3, 224, 224)
    assert transformed.dtype == torch.float32
    assert torch.isfinite(transformed).all()


def test_build_transforms_rejects_unsupported_model():
    with pytest.raises(ValueError, match="Unsupported model"):
        build_transforms("vit_b16", is_train=False)


def test_dataset_converts_rgba_images_to_rgb(tmp_path):
    image_path = tmp_path / "leaf.png"
    Image.new("RGBA", (8, 8), (10, 20, 30, 128)).save(image_path)
    frame = pd.DataFrame({"filepath": ["leaf.png"], "label": [1]})

    dataset = PlantVillageDataset(frame, images_root=tmp_path, transform=None)
    image, label = dataset[0]

    assert image.mode == "RGB"
    assert image.size == (8, 8)
    assert label == 1


def test_set_seed_makes_random_draws_reproducible():
    set_seed(123)
    first_python = random.random()
    first_numpy = float(np.random.rand())
    first_torch = torch.rand(4)

    set_seed(123)
    second_python = random.random()
    second_numpy = float(np.random.rand())
    second_torch = torch.rand(4)

    assert first_python == second_python
    assert first_numpy == second_numpy
    assert torch.equal(first_torch, second_torch)


def test_stratified_subset_is_deterministic_and_keeps_class_coverage():
    frame = pd.DataFrame(
        {
            "filepath": [f"leaf_{i}.jpg" for i in range(20)],
            "label": [0] * 10 + [1] * 10,
        }
    )

    first = stratified_subset(frame, max_samples=6, seed=42)
    second = stratified_subset(frame, max_samples=6, seed=42)

    assert first.equals(second)
    assert len(first) == 6
    assert first["label"].value_counts().to_dict() == {0: 3, 1: 3}
    assert len(frame) == 20


def test_stratified_subset_rejects_non_positive_max_samples():
    frame = pd.DataFrame({"filepath": ["leaf.jpg"], "label": [0]})

    with pytest.raises(ValueError, match="max_samples must be positive"):
        stratified_subset(frame, max_samples=0, seed=42)


def test_compute_class_weights_uses_inverse_frequency():
    frame = pd.DataFrame({"label": [0, 0, 0, 1]})

    weights = compute_class_weights(frame, num_classes=2)

    torch.testing.assert_close(weights, torch.tensor([4 / 6, 2.0]))


def test_compute_class_weights_rejects_missing_classes():
    frame = pd.DataFrame({"label": [0, 0]})

    with pytest.raises(ValueError, match="missing samples"):
        compute_class_weights(frame, num_classes=2)


def test_resolve_device_handles_cpu_and_rejects_unknown_devices():
    assert resolve_device("cpu") == torch.device("cpu")

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")


def test_build_model_rejects_unsupported_model():
    with pytest.raises(ValueError, match="Unsupported model"):
        build_model("vit_b16", num_classes=3, pretrained=False)


def test_load_model_from_checkpoint_restores_weights_and_eval_mode(tmp_path):
    original, _ = build_model("densenet121", num_classes=3, pretrained=False)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_name": "densenet121",
            "num_classes": 3,
            "model_state_dict": original.state_dict(),
        },
        checkpoint_path,
    )

    loaded, metadata = load_model_from_checkpoint(checkpoint_path, torch.device("cpu"))

    assert metadata["model_name"] == "densenet121"
    assert metadata["num_classes"] == 3
    assert not loaded.training
    assert all(not module.training for module in loaded.modules())
    assert torch.equal(loaded.classifier.weight, original.classifier.weight)
    with torch.no_grad():
        logits = loaded(torch.randn(1, 3, 64, 64))
    assert logits.shape == (1, 3)


def test_pick_best_prefers_macro_f1_over_accuracy():
    results = [
        {"model_name": "high_accuracy", "val_macro_f1": 0.80, "val_accuracy": 0.99},
        {"model_name": "high_f1", "val_macro_f1": 0.90, "val_accuracy": 0.85},
    ]

    assert _pick_best(results)["model_name"] == "high_f1"


def test_pick_best_breaks_macro_f1_ties_by_accuracy():
    results = [
        {"model_name": "lower_accuracy", "val_macro_f1": 0.90, "val_accuracy": 0.88},
        {"model_name": "higher_accuracy", "val_macro_f1": 0.90, "val_accuracy": 0.92},
    ]

    assert _pick_best(results)["model_name"] == "higher_accuracy"


def test_update_model_param_rewrites_only_the_model_name(tmp_path):
    params_path = tmp_path / "params.yaml"
    params_path.write_text(
        "data:\n"
        "  revision: abc123\n"
        "\n"
        "train:\n"
        "  model_name: resnet50  # candidates: resnet50, densenet121\n"
        "  epochs: 3\n",
        encoding="utf-8",
    )

    _update_model_param(params_path, "densenet121")

    assert params_path.read_text(encoding="utf-8") == (
        "data:\n"
        "  revision: abc123\n"
        "\n"
        "train:\n"
        "  model_name: densenet121  # candidates: resnet50, densenet121\n"
        "  epochs: 3\n"
    )
