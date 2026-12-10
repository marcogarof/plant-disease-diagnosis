import numpy as np
import pandas as pd
from torch import nn

from plant_disease_diagnosis.field.finetune import is_better, set_phase, train_mode
from plant_disease_diagnosis.field.metrics import field_metrics
from plant_disease_diagnosis.field.split import assign_splits
from plant_disease_diagnosis.modeling.model import build_model


def _rows() -> pd.DataFrame:
    rows = [("test", f"t{i}", 0) for i in range(3)]
    rows += [("train", f"a{i}", 0) for i in range(20)]
    rows += [("train", f"b{i}", 1) for i in range(20)]
    rows += [("train", "t0", 0)]  # also in the official test
    rows += [("train", "a0", 0)]  # repeated in train
    rows += [("train", "x", 0), ("train", "x", 1)]  # same image, two labels
    return pd.DataFrame(rows, columns=["split", "md5", "label"])


def test_splits_have_no_leakage_or_conflicts():
    out = assign_splits(_rows(), val_ratio=0.15, seed=42)
    sets = {name: set(out[name].md5) for name in ("train", "val", "test")}

    assert sets["test"] == {"t0", "t1", "t2"}
    assert not sets["train"] & sets["val"]
    assert not (sets["train"] | sets["val"]) & sets["test"]
    assert "x" not in sets["train"] | sets["val"]
    assert not out["train"].md5.duplicated().any()
    assert out["val"].label.value_counts().to_dict() == {0: 3, 1: 3}
    assert len(out["train"]) + len(out["val"]) == 40


def test_splits_are_deterministic():
    first = assign_splits(_rows(), val_ratio=0.15, seed=42)
    second = assign_splits(_rows(), val_ratio=0.15, seed=42)
    assert first["val"].md5.tolist() == second["val"].md5.tolist()


def test_head_phase_freezes_backbone_and_its_batchnorm():
    model, _ = build_model("densenet121", 38, pretrained=False)
    params = set_phase(model, "head")
    train_mode(model)

    assert sum(p.numel() for p in params) == 1024 * 38 + 38
    assert not any(m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d))


def test_last_block_and_full_phases():
    model, _ = build_model("densenet121", 38, pretrained=False)
    set_phase(model, "last_block")
    train_mode(model)
    assert model.features.denseblock4.denselayer1.norm1.training
    assert not model.features.denseblock3.denselayer1.norm1.training

    set_phase(model, "full")
    train_mode(model)
    assert all(p.requires_grad for p in model.parameters())
    assert model.features.norm0.training


def test_checkpoint_selection_respects_the_source_threshold():
    assert is_better(field_f1=0.5, source_f1=0.96, best_field_f1=0.4, min_source_f1=0.95)
    assert not is_better(field_f1=0.9, source_f1=0.90, best_field_f1=0.4, min_source_f1=0.95)
    assert not is_better(field_f1=0.3, source_f1=0.99, best_field_f1=0.4, min_source_f1=0.95)


def test_metrics_restrict_predictions_to_common_classes():
    logits = np.array([[9.0, 1.0, 0.0, 0.5], [9.0, 0.0, 2.0, 1.0]])
    scores = field_metrics(logits, np.array([1, 2]), common=[1, 2, 3])

    assert scores["accuracy"] == 1.0
    assert scores["accuracy_all_classes"] == 0.0
    assert scores["macro_f1"] == 1.0
