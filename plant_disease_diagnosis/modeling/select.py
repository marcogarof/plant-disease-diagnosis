"""Model selection: train candidates, compare them on validation, keep the best.

Each candidate is trained and evaluated on the validation split only. The winner
is chosen by validation macro-F1 (accuracy as tie-breaker), copied to the
DVC-tracked ``models/model.pt`` path, and optionally evaluated once on test.
"""

import json
import os
from pathlib import Path
import shutil
from typing import Annotated, Any

from loguru import logger
import typer

from plant_disease_diagnosis.config import (
    MODEL_PATH,
    MODELS_DIR,
    PARAMS_FILE,
    REPORTS_DIR,
)
from plant_disease_diagnosis.modeling.evaluate import evaluate_model
from plant_disease_diagnosis.modeling.train import train_model

app = typer.Typer(add_completion=False)

CANDIDATES_DIR = MODELS_DIR / "candidates"
BEST_METADATA_PATH = MODELS_DIR / "train_metadata.json"
SELECTION_METRIC = "macro_f1"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _parse_models(value: str) -> list[str]:
    """Parse a comma-separated candidate list, removing blanks and duplicates."""
    models = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not models:
        raise typer.BadParameter("At least one model must be provided.")
    return models


def _pick_best(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the result with the highest validation macro-F1, then accuracy."""
    return max(
        results,
        key=lambda result: (float(result["val_macro_f1"]), float(result["val_accuracy"])),
    )


def _update_model_param(params_path: Path, model_name: str) -> None:
    """Rewrite train.model_name in params.yaml while preserving the rest of the file."""
    lines = params_path.read_text(encoding="utf-8").splitlines()
    in_train_section = False
    for index, line in enumerate(lines):
        if line.startswith("train:"):
            in_train_section = True
            continue
        if not in_train_section:
            continue
        if line and not line.startswith((" ", "\t")):
            break
        stripped = line.lstrip()
        if stripped.startswith("model_name:"):
            indent = line[: len(line) - len(stripped)]
            _, hash_marker, comment = line.partition("#")
            updated = f"{indent}model_name: {model_name}"
            if hash_marker:
                updated += f"  #{comment}"
            lines[index] = updated
            params_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return
    raise ValueError("Could not find 'model_name' under 'train:' in params.yaml.")


@app.command()
def main(
    models: Annotated[
        str,
        typer.Option(help="Comma-separated candidates to train and compare."),
    ] = "resnet50,densenet121",
    epochs: Annotated[
        int | None,
        typer.Option(help="Override number of epochs for every candidate."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option(help="Override batch size for every candidate."),
    ] = None,
    learning_rate: Annotated[
        float | None,
        typer.Option(help="Override learning rate for every candidate."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(help="Override device (auto, cuda, mps, cpu)."),
    ] = None,
    smoke_test: Annotated[
        bool,
        typer.Option(help="Quick end-to-end run on a small subset for every candidate."),
    ] = False,
    max_samples: Annotated[
        int | None,
        typer.Option(help="Limit validation/test samples (defaults to 76 in smoke mode)."),
    ] = None,
    evaluate_test: Annotated[
        bool,
        typer.Option(help="Evaluate the winning model on the test split at the end."),
    ] = True,
    update_params: Annotated[
        bool,
        typer.Option(help="Write the winning model into train.model_name in params.yaml."),
    ] = True,
) -> None:
    """Train every candidate on the train split and select the best on validation."""
    candidates = _parse_models(models)
    if smoke_test and max_samples is None:
        max_samples = 76

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for model_name in candidates:
        checkpoint_path = CANDIDATES_DIR / f"{model_name}.pt"
        metadata_path = CANDIDATES_DIR / f"{model_name}.json"
        logger.info(f"=== Candidate {model_name}: training ===")
        try:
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
            logger.info(f"=== Candidate {model_name}: validation ===")
            payload = evaluate_model(
                split="val",
                checkpoint_path=checkpoint_path,
                metadata_path=metadata_path,
                batch_size=batch_size,
                device_name=device,
                max_samples=max_samples,
            )
        except Exception as exc:  # noqa: BLE001 - keep going with the other candidates
            logger.exception(f"Candidate {model_name} failed: {exc}")
            results.append(
                {
                    "model_name": model_name,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        results.append(
            {
                "model_name": model_name,
                "status": "ok",
                "checkpoint": str(checkpoint_path),
                "metadata": str(metadata_path),
                "val_accuracy": payload["accuracy"],
                "val_macro_f1": payload["macro_f1"],
                "mlflow_run_id": payload["mlflow_run_id"],
            }
        )

    completed = [result for result in results if result["status"] == "ok"]
    if not completed:
        logger.error("No candidate completed: nothing to select.")
        raise typer.Exit(code=1)

    best = _pick_best(completed)
    logger.info(
        "Selection complete: "
        + ", ".join(f"{result['model_name']}={result['val_macro_f1']:.4f}" for result in completed)
        + f" -> winner={best['model_name']}"
    )

    shutil.copy2(best["checkpoint"], MODEL_PATH)
    shutil.copy2(best["metadata"], BEST_METADATA_PATH)

    # Re-evaluate the deployed checkpoint so local reports match models/model.pt.
    evaluate_model(
        split="val",
        checkpoint_path=MODEL_PATH,
        metadata_path=BEST_METADATA_PATH,
        batch_size=batch_size,
        device_name=device,
        max_samples=max_samples,
    )

    test_payload: dict[str, Any] | None = None
    if evaluate_test:
        test_payload = evaluate_model(
            split="test",
            checkpoint_path=MODEL_PATH,
            metadata_path=BEST_METADATA_PATH,
            batch_size=batch_size,
            device_name=device,
            max_samples=max_samples,
        )

    params_updated = False
    if update_params and not smoke_test:
        _update_model_param(PARAMS_FILE, str(best["model_name"]))
        params_updated = True

    summary: dict[str, Any] = {
        "selection_split": "val",
        "selection_metric": SELECTION_METRIC,
        "winner": best["model_name"],
        "winner_checkpoint": str(MODEL_PATH),
        "winner_metadata": str(BEST_METADATA_PATH),
        "params_updated": params_updated,
        "results": results,
    }
    if test_payload is not None:
        summary["test_metrics"] = {
            "accuracy": test_payload["accuracy"],
            "macro_f1": test_payload["macro_f1"],
            "weighted_f1": test_payload["weighted_f1"],
        }
    _write_json_atomic(REPORTS_DIR / "selection.json", summary)

    logger.success(
        f"Selected {best['model_name']} (val_macro_f1={best['val_macro_f1']:.4f}); "
        f"checkpoint saved to {MODEL_PATH}. Summary: {REPORTS_DIR / 'selection.json'}"
    )


if __name__ == "__main__":
    app()
