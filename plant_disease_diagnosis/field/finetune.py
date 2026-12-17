"""Fine-tune the PlantVillage checkpoint on a mix of PlantVillage and field images."""

import json
from pathlib import Path
from typing import Annotated, Any

from loguru import logger
import mlflow
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
import typer

from plant_disease_diagnosis.config import (
    MODEL_PATH,
    MODELS_DIR,
    PARAMS_FILE,
    load_params,
)
from plant_disease_diagnosis.field.data import (
    ImageDataset,
    field_dataset,
    strong_train_transform,
)
from plant_disease_diagnosis.field.metrics import field_metrics, predict_logits, source_metrics
from plant_disease_diagnosis.field.split import COMMON_LABELS
from plant_disease_diagnosis.modeling.data import (
    PLANTVILLAGE_DIR,
    build_transforms,
    load_split_df,
    stratified_subset,
)
from plant_disease_diagnosis.modeling.model import load_model_from_checkpoint, resolve_device
from plant_disease_diagnosis.modeling.tracking import collect_provenance_tags, configure_mlflow
from plant_disease_diagnosis.modeling.train import (
    _save_checkpoint_atomic,
    _write_json_atomic,
    set_seed,
)

FINETUNED_PATH = MODELS_DIR / "finetuned.pt"
FINETUNED_METADATA_PATH = MODELS_DIR / "finetune_metadata.json"

app = typer.Typer(add_completion=False)


def set_phase(model: nn.Module, phase: str) -> list[nn.Parameter]:
    """Unfreeze the part of DenseNet121 trained in this phase and return its parameters."""
    prefixes = {
        "head": ("classifier.",),
        "last_block": ("classifier.", "features.denseblock4.", "features.norm5."),
        "full": ("",),
    }[phase]
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(prefixes)
    return [param for param in model.parameters() if param.requires_grad]


def train_mode(model: nn.Module) -> None:
    """Training mode, but frozen BatchNorm layers keep their running statistics."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
            module.eval()


def is_better(
    field_f1: float, source_f1: float, best_field_f1: float, min_source_f1: float
) -> bool:
    """Best on field validation, among epochs that did not forget PlantVillage."""
    return source_f1 >= min_source_f1 and field_f1 > best_field_f1


def _loader(dataset, batch_size: int, num_workers: int, sampler=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def finetune_model(  # noqa: PLR0915
    smoke_test: bool = False,
    checkpoint_path: Path = FINETUNED_PATH,
    metadata_path: Path = FINETUNED_METADATA_PATH,
) -> dict[str, Any]:
    """Train in phases, keep the best checkpoint and log the run to MLflow."""
    params = load_params()
    cfg = params["finetune"]
    seed = int(params["split"]["seed"])
    set_seed(seed)

    device = resolve_device(str(params["train"]["device"]))
    model, base = load_model_from_checkpoint(MODEL_PATH, device)
    model_name = str(base["model_name"])
    if model_name != "densenet121":
        raise ValueError(f"Progressive unfreezing supports densenet121, got {model_name}")
    base_meta_path = MODELS_DIR / "train_metadata.json"
    parent_run_id = None
    if base_meta_path.exists():
        parent_run_id = json.loads(base_meta_path.read_text()).get("mlflow_run_id")

    batch_size = int(cfg["batch_size"])
    num_workers = 0 if smoke_test else int(cfg["num_workers"])
    samples_per_epoch = 64 if smoke_test else int(cfg["samples_per_epoch"])
    field_fraction = float(cfg["field_fraction"])
    min_source_f1 = 0.0 if smoke_test else float(cfg["min_source_macro_f1"])
    phases = [
        (str(p["name"]), 1 if smoke_test else int(p["epochs"]), float(p["learning_rate"]))
        for p in cfg["phases"]
    ]

    transform = strong_train_transform()
    field_train = field_dataset("train", transform, max_samples=64 if smoke_test else None)
    source_train = ImageDataset(load_split_df("train"), PLANTVILLAGE_DIR, transform)
    # Every batch is, on average, field_fraction field images and the rest PlantVillage
    weights = [field_fraction / len(field_train)] * len(field_train)
    weights += [(1 - field_fraction) / len(source_train)] * len(source_train)
    sampler = WeightedRandomSampler(
        weights,
        num_samples=samples_per_epoch,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = _loader(
        ConcatDataset([field_train, source_train]), batch_size, num_workers, sampler
    )

    eval_tf = build_transforms(model_name, is_train=False)
    field_val = field_dataset("val", eval_tf, max_samples=64 if smoke_test else None)
    source_val_df = stratified_subset(
        load_split_df("val"), 76 if smoke_test else int(cfg["source_val_samples"]), seed
    )
    field_val_loader = _loader(field_val, batch_size, 0)
    source_val_loader = _loader(
        ImageDataset(source_val_df, PLANTVILLAGE_DIR, eval_tf), batch_size, num_workers
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg["label_smoothing"]))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    configure_mlflow(str(params["train"]["mlflow_experiment"]))
    provenance = collect_provenance_tags()
    run_name = f"{model_name}-finetune-plantdoc" + ("-smoke" if smoke_test else "")
    best_field_f1, metadata = -1.0, None

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({**provenance, "smoke_test": str(smoke_test).lower()})
        if parent_run_id:
            mlflow.set_tag("parent_train_run_id", parent_run_id)
        mlflow.log_params(
            {
                "model_name": model_name,
                "batch_size": batch_size,
                "samples_per_epoch": samples_per_epoch,
                "field_fraction": field_fraction,
                "label_smoothing": cfg["label_smoothing"],
                "weight_decay": cfg["weight_decay"],
                "min_source_macro_f1": min_source_f1,
                "phases": "; ".join(f"{n}:{e}ep@{lr}" for n, e, lr in phases),
                "seed": seed,
                "field_train_samples": len(field_train),
                "field_val_samples": len(field_val),
            }
        )

        epoch = 0
        for phase, epochs, learning_rate in phases:
            optimizer = AdamW(
                set_phase(model, phase),
                lr=learning_rate,
                weight_decay=float(cfg["weight_decay"]),
            )
            for _ in range(epochs):
                epoch += 1
                train_mode(model)
                total_loss, seen = 0.0, 0
                for images, labels in tqdm(train_loader, desc=f"{phase} {epoch}", leave=False):
                    images_dev, labels_dev = images.to(device), labels.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, enabled=use_amp):
                        loss = criterion(model(images_dev), labels_dev)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    total_loss += loss.item() * len(labels)
                    seen += len(labels)

                field = field_metrics(
                    *predict_logits(model, field_val_loader, device), COMMON_LABELS
                )
                source = source_metrics(*predict_logits(model, source_val_loader, device))
                mlflow.log_metrics(
                    {
                        "train_loss": total_loss / seen,
                        "field_val_accuracy": field["accuracy"],
                        "field_val_macro_f1": field["macro_f1"],
                        "source_val_accuracy": source["accuracy"],
                        "source_val_macro_f1": source["macro_f1"],
                    },
                    step=epoch,
                )
                logger.info(
                    f"Epoch {epoch} [{phase}] loss={total_loss / seen:.3f} "
                    f"field_val_f1={field['macro_f1']:.3f} source_val_f1={source['macro_f1']:.3f}"
                )

                if is_better(field["macro_f1"], source["macro_f1"], best_field_f1, min_source_f1):
                    best_field_f1 = field["macro_f1"]
                    _save_checkpoint_atomic(
                        checkpoint_path,
                        {
                            "model_name": model_name,
                            "num_classes": int(base["num_classes"]),
                            "model_state_dict": {
                                k: v.detach().cpu() for k, v in model.state_dict().items()
                            },
                        },
                    )
                    metadata = {
                        "mlflow_run_id": run.info.run_id,
                        "model_name": model_name,
                        "best_epoch": epoch,
                        "best_field_val_macro_f1": field["macro_f1"],
                        "source_val_macro_f1": source["macro_f1"],
                        "smoke_test": smoke_test,
                    }
                    _write_json_atomic(metadata_path, metadata)

        if metadata is None:
            raise RuntimeError(
                f"No epoch kept source_val_macro_f1 >= {min_source_f1}: no checkpoint saved."
            )
        mlflow.log_metrics(
            {"best_field_val_macro_f1": best_field_f1, "best_epoch": metadata["best_epoch"]}
        )
        mlflow.log_artifact(str(checkpoint_path), artifact_path="model")
        mlflow.log_artifact(str(metadata_path), artifact_path="model")
        mlflow.log_artifact(str(PARAMS_FILE), artifact_path="config")

    logger.success(f"Best epoch {metadata['best_epoch']} saved to {checkpoint_path}")
    return metadata


@app.command()
def main(
    smoke_test: Annotated[bool, typer.Option(help="Quick run on a few images.")] = False,
    checkpoint_path: Annotated[Path, typer.Option(help="Output checkpoint.")] = FINETUNED_PATH,
    metadata_path: Annotated[
        Path, typer.Option(help="Output metadata.")
    ] = FINETUNED_METADATA_PATH,
) -> None:
    # A smoke test must never overwrite the real fine-tuned model
    if smoke_test and checkpoint_path == FINETUNED_PATH:
        checkpoint_path = MODELS_DIR / "finetuned-smoke.pt"
        metadata_path = MODELS_DIR / "finetune-smoke.json"
    finetune_model(smoke_test, checkpoint_path, metadata_path)


if __name__ == "__main__":
    app()
