"""Training entrypoint with validation selection and MLflow tracking on DagsHub."""

import json
import os
from pathlib import Path
import random
from typing import Annotated, Any

from loguru import logger
import mlflow
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import typer

from plant_disease_diagnosis.config import (
    LABELS_FILE,
    MODEL_PATH,
    MODELS_DIR,
    PARAMS_FILE,
    load_params,
)
from plant_disease_diagnosis.modeling.data import (
    INPUT_SIZE,
    build_dataloader,
    compute_class_weights,
    load_labels,
    load_split_df,
)
from plant_disease_diagnosis.modeling.evaluate import run_inference
from plant_disease_diagnosis.modeling.model import build_model, resolve_device
from plant_disease_diagnosis.modeling.tracking import collect_provenance_tags, configure_mlflow

app = typer.Typer(add_completion=False)


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_scheduler(
    scheduler_name: str,
    optimizer: torch.optim.Optimizer,
    epochs: int,
) -> CosineAnnealingLR | ReduceLROnPlateau | None:
    if scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if scheduler_name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    if scheduler_name == "none":
        return None
    raise ValueError(
        f"Unsupported scheduler '{scheduler_name}'. Expected 'cosine', 'plateau', or 'none'."
    )


def _save_checkpoint_atomic(path: Path, checkpoint: dict[str, Any]) -> None:
    """Save a checkpoint via a temp file so interruptions cannot corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON via a temp file so interruptions cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float, float]:
    """Train for one epoch and return (loss, accuracy, macro_f1)."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    targets_list: list[np.ndarray] = []
    preds_list: list[np.ndarray] = []

    progress = tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False)
    for images, labels in progress:
        images_dev = images.to(device, non_blocking=(device.type == "cuda"))
        labels_dev = labels.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        logits = model(images_dev)
        loss = criterion(logits, labels_dev)
        loss.backward()
        optimizer.step()

        batch_size = images_dev.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = torch.argmax(logits.detach(), dim=1)
        targets_list.append(labels.cpu().numpy())
        preds_list.append(preds.cpu().numpy())
        progress.set_postfix(loss=f"{loss.item():.4f}")

    y_true = np.concatenate(targets_list)
    y_pred = np.concatenate(preds_list)
    avg_loss = total_loss / total_samples
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def train_model(  # noqa: PLR0915
    model_name: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    device_name: str | None = None,
    smoke_test: bool = False,
    checkpoint_path: Path | None = None,
    metadata_path: Path | None = None,
) -> dict[str, Any]:
    """Train ResNet50 or DenseNet121, select best checkpoint on val, and log to MLflow.

    Checkpoint and metadata paths default to the DVC-tracked locations but can be
    overridden, e.g. by the model-selection script to keep one file per candidate.
    """
    params = load_params()
    train_cfg = params["train"]
    seed = int(params["split"]["seed"])
    set_seed(seed)

    resolved_model = model_name or str(train_cfg["model_name"])
    resolved_epochs = int(
        epochs if epochs is not None else (1 if smoke_test else train_cfg["epochs"])
    )
    resolved_batch_size = int(batch_size or train_cfg["batch_size"])
    resolved_lr = float(learning_rate or train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])
    scheduler_name = str(train_cfg["scheduler"])
    pretrained = bool(train_cfg["pretrained"])
    freeze_backbone = bool(train_cfg["freeze_backbone"])
    use_class_weights = bool(train_cfg["use_class_weights"])
    num_workers = 0 if smoke_test else int(train_cfg["num_workers"])
    device = resolve_device(device_name or str(train_cfg["device"]))

    max_train_samples = 152 if smoke_test else None
    max_val_samples = 76 if smoke_test else None

    labels_map = load_labels(LABELS_FILE)
    num_classes = len(labels_map)

    train_loader, train_df = build_dataloader(
        split="train",
        model_name=resolved_model,
        batch_size=resolved_batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        max_samples=max_train_samples,
        seed=seed,
        shuffle=True,
    )
    val_loader, val_df = build_dataloader(
        split="val",
        model_name=resolved_model,
        batch_size=resolved_batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        max_samples=max_val_samples,
        seed=seed,
        shuffle=False,
    )

    class_weights = None
    if use_class_weights:
        full_train_df = train_df if max_train_samples is None else load_split_df("train")
        class_weights = compute_class_weights(full_train_df, num_classes).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    model, weights_tag = build_model(
        model_name=resolved_model,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )
    model.to(device)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=resolved_lr, weight_decay=weight_decay)
    scheduler = _build_scheduler(scheduler_name, optimizer, resolved_epochs)

    tracking_uri = configure_mlflow(str(train_cfg["mlflow_experiment"]))
    provenance = collect_provenance_tags()
    run_name = f"{resolved_model}-smoke" if smoke_test else resolved_model

    logger.info(
        f"Starting training: model={resolved_model}, weights={weights_tag}, device={device}, "
        f"train={len(train_df)}, val={len(val_df)}, epochs={resolved_epochs}, "
        f"tracking_uri={tracking_uri}"
    )

    resolved_checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else MODEL_PATH
    resolved_metadata_path = (
        Path(metadata_path) if metadata_path is not None else MODELS_DIR / "train_metadata.json"
    )
    resolved_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_metadata_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_macro_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_state_dict: dict[str, Any] | None = None

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                **provenance,
                "model_name": resolved_model,
                "weights": weights_tag,
                "device": str(device),
                "smoke_test": str(smoke_test).lower(),
            }
        )
        mlflow.log_params(
            {
                "model_name": resolved_model,
                "weights": weights_tag,
                "pretrained": pretrained,
                "freeze_backbone": freeze_backbone,
                "epochs": resolved_epochs,
                "batch_size": resolved_batch_size,
                "learning_rate": resolved_lr,
                "weight_decay": weight_decay,
                "optimizer": "adamw",
                "scheduler": scheduler_name,
                "use_class_weights": use_class_weights,
                "seed": seed,
                "device": str(device),
                "num_classes": num_classes,
                "train_samples": len(train_df),
                "val_samples": len(val_df),
                "smoke_test": smoke_test,
                "git_commit": provenance.get("git_commit", "unknown"),
                "data_revision": provenance.get("data_revision", "unknown"),
            }
        )

        def persist_best(run_id: str) -> dict[str, Any]:
            """Persist the best-so-far checkpoint and metadata after each improvement."""
            assert best_state_dict is not None
            _save_checkpoint_atomic(
                resolved_checkpoint_path,
                {
                    "model_name": resolved_model,
                    "weights": weights_tag,
                    "num_classes": num_classes,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_val_acc": best_val_acc,
                    "model_state_dict": best_state_dict,
                },
            )
            metadata = {
                "mlflow_run_id": run_id,
                "model_name": resolved_model,
                "weights": weights_tag,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_acc": best_val_acc,
                "smoke_test": smoke_test,
                "provenance": provenance,
            }
            _write_json_atomic(resolved_metadata_path, metadata)
            return metadata

        for epoch in range(1, resolved_epochs + 1):
            train_loss, train_acc, train_macro_f1 = _train_one_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                total_epochs=resolved_epochs,
            )
            val_loss, val_true, val_pred = run_inference(
                model=model,
                dataloader=val_loader,
                device=device,
                criterion=criterion,
            )
            val_acc = float(accuracy_score(val_true, val_pred))
            val_macro_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))
            current_lr = float(optimizer.param_groups[0]["lr"])

            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_macro_f1)
            elif scheduler is not None:
                scheduler.step()

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "train_macro_f1": train_macro_f1,
                    "val_loss": float(val_loss or 0.0),
                    "val_acc": val_acc,
                    "val_macro_f1": val_macro_f1,
                    "lr": current_lr,
                },
                step=epoch,
            )
            logger.info(
                f"Epoch {epoch}/{resolved_epochs} | "
                f"train_loss={train_loss:.4f} train_f1={train_macro_f1:.4f} | "
                f"val_loss={float(val_loss or 0.0):.4f} val_acc={val_acc:.4f} "
                f"val_f1={val_macro_f1:.4f}"
            )

            if val_macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = val_macro_f1
                best_val_acc = val_acc
                best_epoch = epoch
                # Keep the best weights on CPU: frees accelerator memory and makes
                # the checkpoint usable even if the process is interrupted later.
                best_state_dict = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                persist_best(run.info.run_id)
                logger.info(
                    f"New best checkpoint at epoch {best_epoch} "
                    f"(val_macro_f1={best_val_macro_f1:.4f}) saved to {resolved_checkpoint_path}"
                )

        assert best_state_dict is not None
        metadata = persist_best(run.info.run_id)

        mlflow.log_metrics(
            {
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_acc": best_val_acc,
                "best_epoch": float(best_epoch),
            }
        )
        mlflow.log_artifact(str(resolved_checkpoint_path), artifact_path="model")
        mlflow.log_artifact(str(resolved_metadata_path), artifact_path="model")
        mlflow.log_artifact(str(LABELS_FILE), artifact_path="model")
        mlflow.log_artifact(str(PARAMS_FILE), artifact_path="config")

        model.load_state_dict(best_state_dict)
        input_example = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        try:
            mlflow.pytorch.log_model(
                model.to("cpu"), name="pytorch_model", input_example=input_example
            )
        except (mlflow.exceptions.MlflowException, OSError, RuntimeError) as exc:
            logger.warning(f"Falling back to pickle model serialization: {exc}")
            mlflow.pytorch.log_model(
                model, name="pytorch_model-pickle", serialization_format="pickle"
            )

    logger.success(
        f"Training finished. Best epoch={best_epoch}, "
        f"best_val_macro_f1={best_val_macro_f1:.4f}, saved to {resolved_checkpoint_path}"
    )
    return metadata


@app.command()
def main(
    model_name: Annotated[
        str | None,
        typer.Option(help="Override model_name (resnet50 or densenet121)."),
    ] = None,
    epochs: Annotated[
        int | None,
        typer.Option(help="Override number of training epochs."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option(help="Override training batch size."),
    ] = None,
    learning_rate: Annotated[
        float | None,
        typer.Option(help="Override learning rate."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(help="Override device (auto, cuda, mps, cpu)."),
    ] = None,
    smoke_test: Annotated[
        bool,
        typer.Option(help="Run a quick end-to-end smoke test on a small subset."),
    ] = False,
    checkpoint_path: Annotated[
        Path | None,
        typer.Option(help="Override checkpoint output path (default: models/model.pt)."),
    ] = None,
    metadata_path: Annotated[
        Path | None,
        typer.Option(help="Override training metadata output path."),
    ] = None,
) -> None:
    """CLI entrypoint for training a plant disease classifier."""
    train_model(
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device_name=device,
        smoke_test=smoke_test,
        checkpoint_path=checkpoint_path,
        metadata_path=metadata_path,
    )


if __name__ == "__main__":
    app()
