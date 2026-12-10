"""Download PlantDoc from Hugging Face into data/external/plantdoc."""

import shutil

from huggingface_hub import snapshot_download
from loguru import logger

from plant_disease_diagnosis.config import EXTERNAL_DATA_DIR, load_params

PLANTDOC_DIR = EXTERNAL_DATA_DIR / "plantdoc"


def main() -> None:
    cfg = load_params()["field_data"]
    logger.info(f"Downloading {cfg['source']} at revision {cfg['revision']}")
    snapshot_download(
        repo_id=cfg["source"],
        repo_type="dataset",
        revision=cfg["revision"],
        allow_patterns=["data/*.parquet"],
        local_dir=PLANTDOC_DIR,
    )
    # The local download cache holds timestamps that would change the DVC hash
    shutil.rmtree(PLANTDOC_DIR / ".cache", ignore_errors=True)
    logger.success(f"PlantDoc saved to {PLANTDOC_DIR}")


if __name__ == "__main__":
    main()
