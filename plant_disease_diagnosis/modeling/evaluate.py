"""Model evaluation script and shared inference/metrics utilities."""

import json
from pathlib import Path
from typing import Annotated, Any

from loguru import logger
import matplotlib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader
import typer

from plant_disease_diagnosis.config import (
    FIGURES_DIR,
    LABELS_FILE,
    MODEL_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    load_params,
)
from plant_disease_diagnosis.modeling.data import (
    INPUT_SIZE,
    VALID_SPLITS,
    build_dataloader,
    load_labels,
)
from plant_disease_diagnosis.modeling.model import load_model_from_checkpoint, resolve_device
from plant_disease_diagnosis.modeling.tracking import collect_provenance_tags, configure_mlflow

# Use non-interactive backend so plotting works in headless/CLI runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=C0413,C0411,C0412

app = typer.Typer(add_completion=False)


@torch.inference_mode()
def run_inference(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[float | None, np.ndarray, np.ndarray]:
    """Run model inference over a DataLoader and return loss, targets, and predictions."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    targets_list: list[np.ndarray] = []
    preds_list: list[np.ndarray] = []

    for images, labels in dataloader:
        images_dev = images.to(device, non_blocking=(device.type == "cuda"))
        labels_dev = labels.to(device, non_blocking=(device.type == "cuda"))
        logits = model(images_dev)
        if criterion is not None:
            loss = criterion(logits, labels_dev)
            batch_size = images_dev.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

        preds = torch.argmax(logits, dim=1)
        targets_list.append(labels.cpu().numpy())
        preds_list.append(preds.cpu().numpy())

    y_true = np.concatenate(targets_list) if targets_list else np.array([], dtype=int)
    y_pred = np.concatenate(preds_list) if preds_list else np.array([], dtype=int)
    avg_loss = (
        (total_loss / total_samples) if (criterion is not None and total_samples > 0) else None
    )
    return avg_loss, y_true, y_pred


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels_map: dict[int, str],
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    """Compute aggregate metrics, per-class metrics DataFrame, and confusion matrix."""
    label_ids = sorted(labels_map)
    class_names = [labels_map[idx] for idx in label_ids]

    aggregate = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = [
        {
            "label": idx,
            "class_name": name,
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1_score": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for idx, name in zip(label_ids, class_names, strict=True)
    ]
    per_class_df = pd.DataFrame(per_class_rows)
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    return aggregate, per_class_df, cm


def save_confusion_matrix_figure(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Render and save a labeled 38x38 confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Predicted class", fontsize=11)
    ax.set_ylabel("True class", fontsize=11)
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _read_train_metadata(
    metadata_path: Path = MODELS_DIR / "train_metadata.json",
) -> dict[str, Any]:
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def evaluate_model(  # noqa: PLR0915
    split: str,
    checkpoint_path: Path = MODEL_PATH,
    metadata_path: Path | None = None,
    batch_size: int | None = None,
    device_name: str | None = None,
    max_samples: int | None = None,
    new_run: bool = True,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint on val or test, save reports, and log to MLflow.

    By default each evaluation is logged to a dedicated run named
    ``<model>-eval-<split>``, linked to the training run through the
    ``parent_train_run_id`` tag. Set ``new_run=False`` to append the metrics to
    the training run instead.

    The MLflow run is opened before inference so its duration covers the real
    evaluation time, not only the final logging calls.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'. Expected one of {VALID_SPLITS}.")

    params = load_params()
    train_cfg = params["train"]
    seed = int(params["split"]["seed"])
    resolved_batch_size = int(batch_size or train_cfg["batch_size"])
    num_workers = 0 if max_samples is not None else int(train_cfg["num_workers"])
    device = resolve_device(device_name or train_cfg["device"])

    labels_map = load_labels(LABELS_FILE)
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device=device)
    model_name = str(checkpoint["model_name"])

    dataloader, split_df = build_dataloader(
        split=split,
        model_name=model_name,
        batch_size=resolved_batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        max_samples=max_samples,
        seed=seed,
        shuffle=False,
    )

    class_names = [labels_map[idx] for idx in sorted(labels_map)]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "eval_metrics.json"
    per_class_path = REPORTS_DIR / "eval_per_class.csv"
    cm_csv_path = REPORTS_DIR / "confusion_matrix.csv"
    cm_fig_path = FIGURES_DIR / "confusion_matrix.png"

    resolved_metadata_path = (
        Path(metadata_path) if metadata_path is not None else MODELS_DIR / "train_metadata.json"
    )
    train_meta = _read_train_metadata(resolved_metadata_path)
    train_run_id = train_meta.get("mlflow_run_id")

    configure_mlflow(train_cfg["mlflow_experiment"])
    provenance = collect_provenance_tags()

    run_kwargs: dict[str, Any] = (
        {"run_id": train_run_id}
        if (train_run_id and not new_run)
        else {"run_name": f"{model_name}-eval-{split}"}
    )
    with mlflow.start_run(**run_kwargs) as run:
        is_eval_run = new_run or not train_run_id
        if is_eval_run:
            mlflow.set_tags({**provenance, "eval_split": split, "seed": str(seed)})
            if train_run_id:
                mlflow.set_tag("parent_train_run_id", str(train_run_id))
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "eval_split": split,
                    "seed": seed,
                    "data_revision": provenance.get("data_revision", "unknown"),
                }
            )

        # Inference happens inside the run so MLflow measures the real duration.
        _, y_true, y_pred = run_inference(model, dataloader, device=device)
        aggregate, per_class_df, cm = compute_classification_metrics(y_true, y_pred, labels_map)

        per_class_df.to_csv(per_class_path, index=False, lineterminator="\n")
        pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
            cm_csv_path, lineterminator="\n"
        )
        save_confusion_matrix_figure(
            cm=cm,
            class_names=class_names,
            output_path=cm_fig_path,
            title=f"{model_name} Confusion Matrix ({split}, n={len(split_df)})",
        )

        mlflow.log_metrics(
            {
                f"{split}_accuracy": aggregate["accuracy"],
                f"{split}_macro_f1": aggregate["macro_f1"],
                f"{split}_weighted_f1": aggregate["weighted_f1"],
            }
        )

        payload = {
            "split": split,
            "model_name": model_name,
            "num_samples": len(split_df),
            "accuracy": aggregate["accuracy"],
            "macro_f1": aggregate["macro_f1"],
            "weighted_f1": aggregate["weighted_f1"],
            "checkpoint_path": str(checkpoint_path),
            "mlflow_run_id": run.info.run_id,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        artifact_dir = f"evaluation/{split}"
        mlflow.log_artifact(str(metrics_path), artifact_path=artifact_dir)
        mlflow.log_artifact(str(per_class_path), artifact_path=artifact_dir)
        mlflow.log_artifact(str(cm_csv_path), artifact_path=artifact_dir)
        mlflow.log_artifact(str(cm_fig_path), artifact_path=artifact_dir)

        if is_eval_run:
            input_example = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
            try:
                mlflow.pytorch.log_model(
                    model.to("cpu"), name="model", input_example=input_example
                )
            except (mlflow.exceptions.MlflowException, OSError, RuntimeError) as exc:
                logger.warning(f"Falling back to pickle model serialization: {exc}")
                mlflow.pytorch.log_model(model, name="model-pickle", serialization_format="pickle")

        # Mark the training run only after the evaluation was fully logged.
        if train_run_id:
            client = MlflowClient()
            client.set_tag(train_run_id, f"evaluated_{split}", "true")
            if is_eval_run:
                client.set_tag(train_run_id, f"evaluated_{split}_run_id", run.info.run_id)

    logger.success(
        f"Evaluated {model_name} on '{split}' ({len(split_df)} samples): "
        f"accuracy={aggregate['accuracy']:.4f}, macro_f1={aggregate['macro_f1']:.4f}"
    )
    return payload


@app.command()
def main(
    split: Annotated[
        str | None,
        typer.Option(
            help="Split to evaluate (val or test). Defaults to evaluate.split in params.yaml."
        ),
    ] = None,
    checkpoint: Annotated[
        Path,
        typer.Option(help="Path to trained model checkpoint."),
    ] = MODEL_PATH,
    metadata: Annotated[
        Path | None,
        typer.Option(help="Path to training metadata (default: models/train_metadata.json)."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option(help="Override evaluation batch size."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(help="Override device (auto, cuda, mps, cpu)."),
    ] = None,
    max_samples: Annotated[
        int | None,
        typer.Option(help="Limit number of evaluation samples (for smoke tests)."),
    ] = None,
    new_run: Annotated[
        bool,
        typer.Option(
            "--new-run/--reuse-train-run",
            help=(
                "Log evaluation into a dedicated MLflow run (default) or append "
                "the metrics to the training run."
            ),
        ),
    ] = True,
) -> None:
    """CLI entrypoint for evaluating a trained plant disease model."""
    params = load_params()
    target_split = split or str(params["evaluate"]["split"])
    evaluate_model(
        split=target_split,
        checkpoint_path=checkpoint,
        metadata_path=metadata,
        batch_size=batch_size,
        device_name=device,
        max_samples=max_samples,
        new_run=new_run,
    )


if __name__ == "__main__":
    app()
