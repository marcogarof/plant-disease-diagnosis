import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from plant_disease_diagnosis.modeling import train

pytestmark = pytest.mark.training


class _TinyClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(3, num_classes)

    def forward(self, images):
        return self.fc(self.pool(images).flatten(1))


class _FakeRun:
    info = SimpleNamespace(run_id="fake-run-id")


class _FakeStartRun:
    def __enter__(self):
        return _FakeRun()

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
    def log_params(*args, **kwargs):
        return None

    @staticmethod
    def log_metrics(*args, **kwargs):
        return None

    @staticmethod
    def log_artifact(*args, **kwargs):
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
    sizes = {"train": 8, "val": 4}
    labels = torch.arange(sizes[split]) % 2
    generator = torch.Generator().manual_seed(100 + (0 if split == "train" else 1))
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


def _assert_training_step(device):
    model = nn.Linear(2, 2).to(device)
    features = torch.tensor([[2.0, 0.0], [0.0, -2.0]], device=device)
    labels = torch.tensor([0, 1], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(features), labels)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    assert all(parameter.device.type == device.type for parameter in model.parameters())


def test_loss_decreases_on_repeated_training_over_same_batch():
    train.set_seed(7)
    features = torch.tensor([[2.0, 2.0], [-2.0, -2.0], [2.0, 1.0], [-2.0, -1.0]])
    labels = torch.tensor([0, 1, 0, 1])
    dataloader = DataLoader(TensorDataset(features, labels), batch_size=4, shuffle=False)
    model = nn.Linear(2, 2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)

    first_loss, _, _ = train._train_one_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
        epoch=1,
        total_epochs=5,
    )
    for epoch in range(2, 6):
        final_loss, _, _ = train._train_one_epoch(
            model=model,
            dataloader=dataloader,
            criterion=criterion,
            optimizer=optimizer,
            device=torch.device("cpu"),
            epoch=epoch,
            total_epochs=5,
        )

    assert final_loss < first_loss


def test_model_overfits_a_single_batch():
    train.set_seed(11)
    features = torch.randn(4, 4)
    labels = torch.tensor([0, 1, 0, 1])
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    criterion = nn.CrossEntropyLoss()

    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features), labels)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = model(features).argmax(dim=1)
    assert torch.equal(predictions, labels)
    assert loss.item() < 0.05


def test_train_model_completes_and_saves_checkpoint_and_metadata(tmp_path, monkeypatch):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"0": "class_0", "1": "class_1"}), encoding="utf-8")
    checkpoint_path = tmp_path / "model.pt"
    metadata_path = tmp_path / "metadata.json"

    monkeypatch.setattr(train, "LABELS_FILE", labels_path)
    monkeypatch.setattr(train, "load_params", _synthetic_params)
    monkeypatch.setattr(train, "configure_mlflow", lambda experiment: "fake://tracking")
    monkeypatch.setattr(
        train,
        "collect_provenance_tags",
        lambda: {"data_revision": "test", "git_commit": "test"},
    )
    monkeypatch.setattr(train, "mlflow", _FakeMlflow())
    monkeypatch.setattr(train, "build_dataloader", _fake_build_dataloader)
    monkeypatch.setattr(
        train,
        "build_model",
        lambda model_name, num_classes, pretrained, freeze_backbone: (
            _TinyClassifier(num_classes),
            "random_init",
        ),
    )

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


def test_training_step_runs_on_cpu():
    _assert_training_step(torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_training_step_runs_on_cuda():
    _assert_training_step(torch.device("cuda"))
