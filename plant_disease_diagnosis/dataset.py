"""Download PlantVillage from Hugging Face into data/raw/plantvillage."""

from pathlib import Path, PurePosixPath
import shutil
import zipfile

from huggingface_hub import hf_hub_download
from loguru import logger
from tqdm import tqdm

from plant_disease_diagnosis.config import RAW_DATA_DIR, load_params

PLANTVILLAGE_DIR = RAW_DATA_DIR / "plantvillage"
LEAF_MAP_NAME = "leaf-map.json"


def extract_variant(archive: Path, variant: str, destination: Path) -> int:
    """Extract raw/<variant>/<class>/<image> from the archive to destination/<variant>/..."""
    with zipfile.ZipFile(archive) as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir() and info.filename.startswith(f"raw/{variant}/")
        ]
        if not members:
            raise ValueError(f"No files found for variant '{variant}' in {archive}")

        for info in tqdm(members, desc=f"Extracting {variant}"):
            relative = PurePosixPath(info.filename).relative_to("raw")
            if ".." in relative.parts:
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, open(target, "wb") as output:
                shutil.copyfileobj(source, output)

    return len(members)


def main() -> None:
    data = load_params()["data"]
    download = {"repo_id": data["source"], "repo_type": "dataset", "revision": data["revision"]}

    logger.info(f"Downloading {data['source']} at revision {data['revision']}")
    archive = Path(hf_hub_download(filename="data.zip", **download))
    leaf_map = Path(hf_hub_download(filename=f"leaf_grouping/{LEAF_MAP_NAME}", **download))

    # Start from an empty folder so that no file of a previous run survives
    if PLANTVILLAGE_DIR.exists():
        shutil.rmtree(PLANTVILLAGE_DIR)
    PLANTVILLAGE_DIR.mkdir(parents=True)

    count = extract_variant(archive, data["variant"], PLANTVILLAGE_DIR)
    shutil.copyfile(leaf_map, PLANTVILLAGE_DIR / LEAF_MAP_NAME)
    logger.success(f"Extracted {count} images to {PLANTVILLAGE_DIR}")


if __name__ == "__main__":
    main()
