import json
import math
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader

from plant_disease_diagnosis.modeling import data as modeling_data
from plant_disease_diagnosis.modeling import evaluate, select
from plant_disease_diagnosis.modeling.data import (
    PlantVillageDataset,
    build_transforms,
)
from plant_disease_diagnosis.modeling.evaluate import run_inference
from plant_disease_diagnosis.modeling.model import build_model


def _write_synthetic_images(root, count=4):
    rows = []
    for index in range(count):
        label = index % 2
        relative_path = f"class_{label}/leaf_{index}.png"
        image_path = root / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (index * 30, 80, 120)).save(image_path)
        rows.append({"filepath": relative_path, "label": label})
    return pd.DataFrame(rows)


def _save_checkpoint(path, num_classes=2):
    model, _ = build_model("densenet121", num_classes=num_classes, pretrained=False)
    torch.save(
        {
            "model_name": "densenet121",
            "num_classes": num_classes,
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def test_dataloader_through_model_produces_predictions(tmp_path):
    raw_root = tmp_path / "raw"
    frame = _write_synthetic_images(raw_root, count=4)
    dataset = PlantVillageDataset(
        frame,
        images_root=raw_root,
        transform=build_transforms("densenet121", is_train=False),
    )
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    model, _ = build_model("densenet121", num_classes=2, pretrained=False)

    loss, y_true, y_pred = run_inference(
        model,
        dataloader,
        torch.device("cpu"),
        criterion=nn.CrossEntropyLoss(),
    )

    assert loss is not None
    assert math.isfinite(loss)
    assert y_true.tolist() == frame["label"].tolist()
    assert y_pred.shape == (4,)
    assert set(y_pred.tolist()) <= {0, 1}


def test_evaluate_model_respects_max_samples_on_synthetic_split(tmp_path, monkeypatch):
    raw_root = tmp_path / "raw"
    frame = _write_synthetic_images(raw_root, count=4)
    frame.to_csv(tmp_path / "test.csv", index=False)
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"0": "class_0", "1": "class_1"}), encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    _save_checkpoint(checkpoint_path)

    reports_dir = tmp_path / "reports"
    figures_dir = reports_dir / "figures"
    monkeypatch.setattr(evaluate, "LABELS_FILE", labels_path)
    monkeypatch.setattr(evaluate, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(evaluate, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(
        evaluate,
        "load_params",
        lambda: {
            "split": {"seed": 42},
            "train": {
                "batch_size": 2,
                "num_workers": 0,
                "device": "cpu",
                "mlflow_experiment": "test-experiment",
            },
        },
    )

    real_load_split_df = modeling_data.load_split_df
    monkeypatch.setattr(
        modeling_data,
        "load_split_df",
        lambda split: real_load_split_df(split, processed_dir=tmp_path),
    )
    real_dataset = modeling_data.PlantVillageDataset
    monkeypatch.setattr(
        modeling_data,
        "PlantVillageDataset",
        lambda df, transform: real_dataset(df, images_root=raw_root, transform=transform),
    )

    class _FakeRun:
        info = type("Info", (), {"run_id": "fake-eval-run"})()

    class _FakeStartRun:
        def __enter__(self):
            return _FakeRun()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(evaluate, "configure_mlflow", lambda experiment: "fake://tracking")
    monkeypatch.setattr(evaluate, "collect_provenance_tags", lambda: {"data_revision": "test"})
    fake_mlflow = SimpleNamespace(
        start_run=lambda **kwargs: _FakeStartRun(),
        set_tags=lambda *args, **kwargs: None,
        log_params=lambda *args, **kwargs: None,
        log_metrics=lambda *args, **kwargs: None,
        log_artifact=lambda *args, **kwargs: None,
        pytorch=SimpleNamespace(log_model=lambda *args, **kwargs: None),
    )
    monkeypatch.setattr(evaluate, "mlflow", fake_mlflow)

    payload = evaluate.evaluate_model(
        split="test",
        checkpoint_path=checkpoint_path,
        metadata_path=tmp_path / "metadata.json",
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
    assert payload["checkpoint_path"] == str(checkpoint_path)

    metrics_path = reports_dir / "eval_metrics.json"
    assert metrics_path.is_file()
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["num_samples"] == 3
    assert (reports_dir / "eval_per_class.csv").is_file()
    assert (reports_dir / "confusion_matrix.csv").is_file()
    assert (figures_dir / "confusion_matrix.png").is_file()


def test_select_promotes_best_existing_candidate(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    candidates_dir = models_dir / "candidates"
    candidates_dir.mkdir(parents=True)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    model_path = models_dir / "model.pt"
    best_metadata_path = models_dir / "train_metadata.json"
    params_path = tmp_path / "params.yaml"
    params_path.write_text("train:\n  model_name: resnet50\n  epochs: 1\n", encoding="utf-8")

    candidates = [
        ("resnet50", 0.80, 0.90, "run-resnet"),
        ("densenet121", 0.95, 0.88, "run-densenet"),
    ]
    for model_name, macro_f1, accuracy, run_id in candidates:
        (candidates_dir / f"{model_name}.pt").write_bytes(f"weights-{model_name}".encode())
        (candidates_dir / f"{model_name}.json").write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "best_val_macro_f1": macro_f1,
                    "best_val_acc": accuracy,
                    "mlflow_run_id": run_id,
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(select, "CANDIDATES_DIR", candidates_dir)
    monkeypatch.setattr(select, "MODEL_PATH", model_path)
    monkeypatch.setattr(select, "BEST_METADATA_PATH", best_metadata_path)
    monkeypatch.setattr(select, "PARAMS_FILE", params_path)
    monkeypatch.setattr(select, "REPORTS_DIR", reports_dir)

    evaluate_calls = []

    def fake_evaluate(**kwargs):
        evaluate_calls.append(kwargs)
        return {"accuracy": 0.91, "macro_f1": 0.89, "weighted_f1": 0.90}

    monkeypatch.setattr(select, "evaluate_model", fake_evaluate)

    select.main(
        models="resnet50,densenet121",
        epochs=1,
        batch_size=2,
        learning_rate=0.001,
        device="cpu",
        smoke_test=False,
        max_samples=4,
        evaluate_test=True,
        update_params=True,
        from_existing=True,
    )

    winner_metadata = candidates_dir / "densenet121.json"
    assert model_path.read_bytes() == b"weights-densenet121"
    assert best_metadata_path.read_bytes() == winner_metadata.read_bytes()
    assert "model_name: densenet121" in params_path.read_text(encoding="utf-8")

    selection = json.loads((reports_dir / "selection.json").read_text(encoding="utf-8"))
    assert selection["winner"] == "densenet121"
    assert selection["mode"] == "from_existing"
    assert selection["params_updated"] is True
    assert selection["test_metrics"] == {
        "accuracy": 0.91,
        "macro_f1": 0.89,
        "weighted_f1": 0.90,
    }
    assert len(selection["results"]) == 2
    assert len(evaluate_calls) == 1
    assert evaluate_calls[0]["split"] == "test"
    assert evaluate_calls[0]["checkpoint_path"] == model_path
    assert evaluate_calls[0]["metadata_path"] == best_metadata_path
    assert evaluate_calls[0]["max_samples"] == 4
