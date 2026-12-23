"""Model selection: compare candidates on validation and promote the best.

Two modes:

* training mode (default): train one or more candidates sequentially, evaluate
  each on validation and promote the best;
* --from-existing: skip training, compare the candidates already saved on disk
  (e.g. from previous sessions) and promote the best.

In both cases the test split is evaluated only at the end, and only for the
promoted model, so it is never used to choose between models. Each evaluation
is logged to its own MLflow run, linked to the training run.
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
    PROJ_ROOT,
    REPORTS_DIR,
)
from plant_disease_diagnosis.modeling.evaluate import evaluate_model
from plant_disease_diagnosis.modeling.train import train_model

app = typer.Typer(add_completion=False)

CANDIDATES_DIR = MODELS_DIR / "candidates"
BEST_METADATA_PATH = MODELS_DIR / "train_metadata.json"
SELECTION_METRIC = "macro_f1"


def _relative_path(path: Path) -> str:
    """Return a project-relative POSIX path so reports stay portable across machines."""
    try:
        return path.resolve().relative_to(PROJ_ROOT).as_posix()
    except ValueError:
        return str(path)


def _json_default(value: Any) -> str:
    """Serialize Path objects as project-relative strings."""
    if isinstance(value, Path):
        return _relative_path(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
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


def _read_metadata(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(f"Skipping unreadable metadata {path}: {exc}")
        return None
    return payload if isinstance(payload, dict) else None


def _load_existing_results(candidates: list[str]) -> list[dict[str, Any]]:
    """Collect validation results of candidates already trained on disk.

    Reads ``models/candidates/<model>.json`` plus the DVC-tracked
    ``models/train_metadata.json`` (e.g. from a ``dvc repro train`` run).
    Smoke-test candidates are ignored, and duplicates are removed by run id.
    """
    entries: list[tuple[Path, Path]] = [
        (path, CANDIDATES_DIR / f"{path.stem}.pt")
        for path in sorted(CANDIDATES_DIR.glob("*.json"))
    ]
    if BEST_METADATA_PATH.exists():
        entries.append((BEST_METADATA_PATH, MODEL_PATH))

    results: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    for metadata_path, checkpoint_path in entries:
        payload = _read_metadata(metadata_path)
        if payload is None:
            continue
        model_name = str(payload.get("model_name", ""))
        if model_name not in candidates:
            continue
        if bool(payload.get("smoke_test", False)):
            logger.info(f"Ignoring smoke-test candidate: {metadata_path}")
            continue
        run_id = str(payload.get("mlflow_run_id", ""))
        if run_id and run_id in seen_run_ids:
            continue
        if "best_val_macro_f1" not in payload or "best_val_acc" not in payload:
            logger.warning(f"Skipping metadata without validation metrics: {metadata_path}")
            continue
        if not checkpoint_path.exists():
            results.append(
                {
                    "model_name": model_name,
                    "status": "missing_checkpoint",
                    "checkpoint": checkpoint_path,
                    "metadata": metadata_path,
                }
            )
            continue

        if run_id:
            seen_run_ids.add(run_id)
        results.append(
            {
                "model_name": model_name,
                "status": "ok",
                "checkpoint": checkpoint_path,
                "metadata": metadata_path,
                "val_accuracy": float(payload["best_val_acc"]),
                "val_macro_f1": float(payload["best_val_macro_f1"]),
                "mlflow_run_id": run_id,
            }
        )
    return results


@app.command()
def main(
    models: Annotated[
        str,
        typer.Option(help="Comma-separated candidates to train or compare."),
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
    from_existing: Annotated[
        bool,
        typer.Option(
            help="Skip training: compare candidates already saved under models/candidates."
        ),
    ] = False,
) -> None:
    """Train or compare candidates, promote the best on validation, then test it."""
    candidates = _parse_models(models)
    if from_existing and smoke_test:
        raise typer.BadParameter("--from-existing cannot be combined with --smoke-test.")
    if smoke_test and max_samples is None:
        max_samples = 76

    results: list[dict[str, Any]]
    if from_existing:
        logger.info(f"Comparing existing candidates: {', '.join(candidates)}")
        results = _load_existing_results(candidates)
    else:
        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        results = []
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
                    new_run=True,
                )
            # Keep going with the other candidates
            except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-exception-caught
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
                    "checkpoint": checkpoint_path,
                    "metadata": metadata_path,
                    "val_accuracy": payload["accuracy"],
                    "val_macro_f1": payload["macro_f1"],
                    "mlflow_run_id": payload["mlflow_run_id"],
                }
            )

    completed = [result for result in results if result["status"] == "ok"]
    if not completed:
        logger.error("No candidate available: nothing to select.")
        raise typer.Exit(code=1)

    best = _pick_best(completed)
    logger.info(
        "Selection complete: "
        + ", ".join(f"{result['model_name']}={result['val_macro_f1']:.4f}" for result in completed)
        + f" -> winner={best['model_name']}"
    )

    shutil.copy2(best["checkpoint"], MODEL_PATH)
    shutil.copy2(best["metadata"], BEST_METADATA_PATH)

    if not from_existing:
        # Re-evaluate the freshly deployed checkpoint so local reports match it.
        evaluate_model(
            split="val",
            checkpoint_path=MODEL_PATH,
            metadata_path=BEST_METADATA_PATH,
            batch_size=batch_size,
            device_name=device,
            max_samples=max_samples,
            new_run=True,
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
            new_run=True,
        )

    params_updated = False
    if update_params and not smoke_test:
        _update_model_param(PARAMS_FILE, str(best["model_name"]))
        params_updated = True

    summary: dict[str, Any] = {
        "mode": "from_existing" if from_existing else "train",
        "selection_split": "val",
        "selection_metric": SELECTION_METRIC,
        "winner": best["model_name"],
        "winner_checkpoint": MODEL_PATH,
        "winner_metadata": BEST_METADATA_PATH,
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
