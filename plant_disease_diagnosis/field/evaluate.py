"""Evaluate a checkpoint on the PlantDoc test set and on the PlantVillage test set."""

import json
from pathlib import Path
from typing import Annotated, Any

from loguru import logger
import mlflow
import pandas as pd
from torch.utils.data import DataLoader
import typer

from plant_disease_diagnosis.config import MODEL_PATH, MODELS_DIR, REPORTS_DIR, load_params
from plant_disease_diagnosis.field.data import field_dataset
from plant_disease_diagnosis.field.finetune import FINETUNED_METADATA_PATH, FINETUNED_PATH
from plant_disease_diagnosis.field.metrics import field_metrics, predict_logits, source_metrics
from plant_disease_diagnosis.field.split import COMMON_LABELS
from plant_disease_diagnosis.modeling.data import build_dataloader, build_transforms, load_labels
from plant_disease_diagnosis.modeling.model import load_model_from_checkpoint, resolve_device
from plant_disease_diagnosis.modeling.tracking import collect_provenance_tags, configure_mlflow

CHECKPOINTS = {
    "baseline": (MODEL_PATH, MODELS_DIR / "train_metadata.json"),
    "finetuned": (FINETUNED_PATH, FINETUNED_METADATA_PATH),
}

app = typer.Typer(add_completion=False)


def per_class_recall(logits, y, names: dict[int, str]) -> pd.DataFrame:
    pred = [COMMON_LABELS[i] for i in logits[:, COMMON_LABELS].argmax(axis=1)]
    frame = pd.DataFrame({"label": y, "hit": y == pred})
    out = frame.groupby("label")["hit"].agg(recall="mean", support="size").reset_index()
    out.insert(1, "class_name", out["label"].map(names))
    return out


def evaluate_checkpoint(
    name: str,
    checkpoint_path: Path,
    metadata_path: Path,
    output_dir: Path = REPORTS_DIR,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Write reports/field_<name>.json and log the metrics to MLflow.

    The fine-tuned metrics are added to its training run; the baseline gets a
    run of its own, linked to the original training run.
    """
    params = load_params()
    cfg = params["finetune"]
    device = resolve_device(str(params["train"]["device"]))
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)
    model_name = str(checkpoint["model_name"])
    batch_size = int(cfg["batch_size"])

    field_loader = DataLoader(
        field_dataset("test", build_transforms(model_name, is_train=False), max_samples),
        batch_size=batch_size,
    )
    source_loader, _ = build_dataloader(
        "test",
        model_name,
        batch_size,
        num_workers=0 if max_samples else int(cfg["num_workers"]),
        max_samples=max_samples,
    )

    run_id = None
    if metadata_path.exists():
        run_id = json.loads(metadata_path.read_text()).get("mlflow_run_id")

    configure_mlflow(str(params["train"]["mlflow_experiment"]))
    if name == "finetuned" and run_id:
        run_kwargs: dict[str, Any] = {"run_id": run_id}
    else:
        run_kwargs = {"run_name": f"{model_name}-eval-field-{name}"}

    with mlflow.start_run(**run_kwargs) as run:
        if "run_name" in run_kwargs:
            mlflow.set_tags({**collect_provenance_tags(), "eval_split": "field_test"})
            if max_samples:
                mlflow.set_tag("smoke_test", "true")
            if run_id:
                mlflow.set_tag("parent_train_run_id", run_id)

        logits, y = predict_logits(model, field_loader, device)
        field = field_metrics(logits, y, COMMON_LABELS)
        source = source_metrics(*predict_logits(model, source_loader, device))
        payload = {f"field_test_{k}": v for k, v in field.items()}
        payload |= {f"source_test_{k}": v for k, v in source.items()}
        mlflow.log_metrics(payload)

        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / f"field_{name}.json"
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        per_class_path = output_dir / f"field_{name}_per_class.csv"
        per_class_recall(logits, y, load_labels()).to_csv(
            per_class_path, index=False, lineterminator="\n"
        )
        mlflow.log_artifact(str(metrics_path), artifact_path="field")
        mlflow.log_artifact(str(per_class_path), artifact_path="field")
        logger.success(f"{name} (MLflow run {run.info.run_id}): {json.dumps(payload, indent=2)}")
    return payload


@app.command()
def main(
    model: Annotated[str, typer.Option(help="baseline or finetuned.")] = "baseline",
) -> None:
    if model not in CHECKPOINTS:
        raise typer.BadParameter(f"Expected one of {tuple(CHECKPOINTS)}.")
    evaluate_checkpoint(model, *CHECKPOINTS[model])


if __name__ == "__main__":
    app()
