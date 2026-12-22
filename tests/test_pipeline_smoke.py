import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from plant_disease_diagnosis.modeling import evaluate, train
from plant_disease_diagnosis.modeling.model import load_model_from_checkpoint


class _FakeRun:
    def __init__(self, run_id="fake-run-id"):
        self.info = SimpleNamespace(run_id=run_id)


class _FakeStartRun:
    def __init__(self, run_id="fake-run-id"):
        self.run_id = run_id

    def __enter__(self):
        return _FakeRun(self.run_id)

    def __exit__(self, *args):
        return False


class _FakeMlflow:
    def __init__(self):
        self.pytorch = SimpleNamespace(log_model=lambda *args, **kwargs: None)
        self.exceptions = SimpleNamespace(MlflowException=RuntimeError)

    @staticmethod
    def start_run(**kwargs):
        return _FakeStartRun()

    @staticmethod
    def set_tags(*args, **kwargs):
        return None

    @staticmethod
    def set_tag(*args, **kwargs):
        return None

    @staticmethod
    def log_params(*args, **kwargs):
        return None

    @staticmethod
    def log_metrics(*args, **kwargs):
        return None

    @staticmethod
    def log_artifact(*args, **kwargs):
        return None


class _FakeMlflowClient:
    def __init__(self, *args, **kwargs):
        pass

    def set_tag(self, *args, **kwargs):
        return None


def _synthetic_params():
    return {
        "split": {"seed": 42},
        "train": {
            "model_name": "densenet121",
            "pretrained": False,
            "freeze_backbone": False,
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "scheduler": "none",
            "use_class_weights": False,
            "num_workers": 0,
            "device": "cpu",
            "mlflow_experiment": "test-experiment",
        },
    }


def _fake_build_dataloader(  # noqa: PLR0913, PLR0917
    split,
    model_name,
    batch_size,
    num_workers=0,
    pin_memory=False,
    max_samples=None,
    seed=42,
    shuffle=None,
):
    sizes = {"train": 8, "val": 4, "test": 6}
    labels = torch.arange(sizes[split]) % 2
    split_offset = {"train": 0, "val": 1, "test": 2}[split]
    generator = torch.Generator().manual_seed(100 + split_offset)
    images = torch.randn((sizes[split], 3, 32, 32), generator=generator)
    if max_samples is not None:
        images = images[:max_samples]
        labels = labels[:max_samples]

    frame = pd.DataFrame({"label": labels.tolist()})
    use_shuffle = (split == "train") if shuffle is None else shuffle
    loader_generator = torch.Generator().manual_seed(seed) if use_shuffle else None
    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=use_shuffle,
        generator=loader_generator,
        num_workers=0,
    )
    return loader, frame


def _prepare_smoke_test(tmp_path, monkeypatch):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"0": "class_0", "1": "class_1"}), encoding="utf-8")

    monkeypatch.setattr(train, "LABELS_FILE", labels_path)
    monkeypatch.setattr(evaluate, "LABELS_FILE", labels_path)
    monkeypatch.setattr(train, "load_params", _synthetic_params)
    monkeypatch.setattr(evaluate, "load_params", _synthetic_params)
    monkeypatch.setattr(train, "configure_mlflow", lambda experiment: "fake://tracking")
    monkeypatch.setattr(evaluate, "configure_mlflow", lambda experiment: "fake://tracking")
    monkeypatch.setattr(
        train,
        "collect_provenance_tags",
        lambda: {"data_revision": "test", "git_commit": "test"},
    )
    monkeypatch.setattr(
        evaluate,
        "collect_provenance_tags",
        lambda: {"data_revision": "test", "git_commit": "test"},
    )
    monkeypatch.setattr(train, "mlflow", _FakeMlflow())
    monkeypatch.setattr(evaluate, "mlflow", _FakeMlflow())
    monkeypatch.setattr(evaluate, "MlflowClient", _FakeMlflowClient)
    monkeypatch.setattr(train, "build_dataloader", _fake_build_dataloader)
    monkeypatch.setattr(evaluate, "build_dataloader", _fake_build_dataloader)

    reports_dir = tmp_path / "reports"
    figures_dir = reports_dir / "figures"
    monkeypatch.setattr(evaluate, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(evaluate, "FIGURES_DIR", figures_dir)
    return reports_dir


def test_system_smoke_train_and_evaluate_pipeline(tmp_path, monkeypatch):
    reports_dir = _prepare_smoke_test(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "models" / "smoke.pt"
    metadata_path = tmp_path / "models" / "smoke.json"

    metadata = train.train_model(
        checkpoint_path=checkpoint_path,
        metadata_path=metadata_path,
        device_name="cpu",
    )

    assert checkpoint_path.is_file()
    assert metadata_path.is_file()
    assert metadata["model_name"] == "densenet121"
    assert metadata["seed"] == 42
    assert metadata["best_epoch"] == 1
    assert 0.0 <= metadata["best_val_macro_f1"] <= 1.0
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == metadata

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["model_name"] == "densenet121"
    assert checkpoint["num_classes"] == 2
    assert "model_state_dict" in checkpoint

    model, _ = load_model_from_checkpoint(checkpoint_path, torch.device("cpu"))
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 2)

    payload = evaluate.evaluate_model(
        split="test",
        checkpoint_path=checkpoint_path,
        metadata_path=metadata_path,
        batch_size=2,
        device_name="cpu",
        max_samples=3,
        new_run=True,
    )

    assert payload["split"] == "test"
    assert payload["model_name"] == "densenet121"
    assert payload["num_samples"] == 3
    assert 0.0 <= payload["accuracy"] <= 1.0
    assert 0.0 <= payload["macro_f1"] <= 1.0
    assert 0.0 <= payload["weighted_f1"] <= 1.0

    assert (reports_dir / "eval_metrics.json").is_file()
    assert (reports_dir / "eval_per_class.csv").is_file()
    assert (reports_dir / "confusion_matrix.csv").is_file()
    assert (reports_dir / "figures" / "confusion_matrix.png").is_file()
    per_class = pd.read_csv(reports_dir / "eval_per_class.csv")
    assert len(per_class) == 2
    assert set(per_class["class_name"]) == {"class_0", "class_1"}


def test_system_training_is_reproducible_with_same_seed(tmp_path, monkeypatch):
    _prepare_smoke_test(tmp_path, monkeypatch)
    first_checkpoint = tmp_path / "run1" / "model.pt"
    first_metadata = tmp_path / "run1" / "metadata.json"
    second_checkpoint = tmp_path / "run2" / "model.pt"
    second_metadata = tmp_path / "run2" / "metadata.json"

    first = train.train_model(
        checkpoint_path=first_checkpoint,
        metadata_path=first_metadata,
        device_name="cpu",
    )
    second = train.train_model(
        checkpoint_path=second_checkpoint,
        metadata_path=second_metadata,
        device_name="cpu",
    )

    assert first["seed"] == second["seed"] == 42
    assert first["best_epoch"] == second["best_epoch"]
    assert first["best_val_macro_f1"] == pytest.approx(second["best_val_macro_f1"])
    assert first["best_val_acc"] == pytest.approx(second["best_val_acc"])

    first_state = torch.load(first_checkpoint, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    second_state = torch.load(second_checkpoint, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    assert first_state.keys() == second_state.keys()
    for key in first_state:
        assert torch.equal(first_state[key], second_state[key])
