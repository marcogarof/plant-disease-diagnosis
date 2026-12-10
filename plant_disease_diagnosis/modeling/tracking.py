"""MLflow configuration and Git/DVC provenance metadata helpers."""

import os
from pathlib import Path
import subprocess
from typing import Any

import mlflow
import yaml

from plant_disease_diagnosis.config import PROJ_ROOT


def configure_mlflow(experiment_name: str) -> str:
    """Configure MLflow tracking URI from environment and select the experiment."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return mlflow.get_tracking_uri()


def _run_git(args: list[str], cwd: Path = PROJ_ROOT) -> str | None:
    """Run a read-only git command and return stripped stdout, or None on failure."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def get_git_metadata() -> dict[str, str]:
    """Return current git commit hash and clean/dirty working tree status."""
    commit = _run_git(["rev-parse", "HEAD"]) or "unknown"
    status = _run_git(["status", "--porcelain"])
    dirty = "unknown" if status is None else str(bool(status)).lower()
    return {"git_commit": commit, "git_dirty": dirty}


def get_dvc_data_provenance(dvc_lock_path: Path = PROJ_ROOT / "dvc.lock") -> dict[str, str]:
    """Extract dataset revision and output md5 hashes from dvc.lock."""
    if not dvc_lock_path.exists():
        return {}

    lock_data: dict[str, Any] = yaml.safe_load(dvc_lock_path.read_text(encoding="utf-8")) or {}
    stages = lock_data.get("stages", {})
    provenance: dict[str, str] = {}

    download_stage = stages.get("download", {})
    download_params = download_stage.get("params", {}).get("params.yaml", {})
    if "data.revision" in download_params:
        provenance["data_revision"] = str(download_params["data.revision"])

    path_to_tag = {
        "data/raw/plantvillage": "dvc_raw_md5",
        "data/interim/manifest.csv": "dvc_manifest_md5",
        "data/processed/labels.json": "dvc_labels_md5",
        "data/processed/train.csv": "dvc_train_md5",
        "data/processed/val.csv": "dvc_val_md5",
        "data/processed/test.csv": "dvc_test_md5",
    }
    for stage in stages.values():
        for out in stage.get("outs", []):
            tag_name = path_to_tag.get(out.get("path", ""))
            if tag_name and "md5" in out:
                provenance[tag_name] = str(out["md5"])

    return provenance


def collect_provenance_tags() -> dict[str, str]:
    """Combine Git and DVC data provenance into flat MLflow tag/param strings."""
    return {**get_git_metadata(), **get_dvc_data_provenance()}
