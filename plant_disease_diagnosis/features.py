"""Build the image manifest (with leaf ids) and the label map."""

import json

from loguru import logger
import pandas as pd

from plant_disease_diagnosis.config import INTERIM_DATA_DIR, LABELS_FILE, load_params
from plant_disease_diagnosis.dataset import LEAF_MAP_NAME, PLANTVILLAGE_DIR

MANIFEST_PATH = INTERIM_DATA_DIR / "manifest.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
COLUMNS = ["filepath", "label", "class_name", "crop", "disease", "leaf_id", "leaf_source"]


def image_key(filename: str) -> str:
    """Reduce a file name to the key used in leaf-map.json.

    Follows the rule of the dataset's loading script (plant_village.py).
    """
    key = filename.replace("_final_masked", "").split("___")[-1].split("copy")[0]
    for extension in (".jpg", ".JPG", ".png", ".PNG"):
        key = key.replace(extension, "")
    return key.strip().lower()


def find_leaf(filename: str, class_name: str, leaf_map: dict[str, list[str]]) -> tuple[str, str]:
    """Return (leaf_id, leaf_source) for one image.

    leaf_source is 'map' when the leaf comes from leaf-map.json and 'filename'
    when the map has no answer and the id is derived from the file name.
    """
    key = image_key(filename)
    candidates = leaf_map.get(key, [])
    if len(candidates) == 1:
        return candidates[0], "map"
    for candidate in candidates:
        if class_name in candidate:
            return candidate, "map"
    # Prefixed with the class so that equal file names in two classes stay apart
    return f"{class_name}:::file:{key}", "filename"


def build_manifest(variant: str) -> pd.DataFrame:
    """List every image of the variant, in a stable order."""
    images_dir = PLANTVILLAGE_DIR / variant
    leaf_map = json.loads((PLANTVILLAGE_DIR / LEAF_MAP_NAME).read_text(encoding="utf-8"))

    # Sort on POSIX strings: the order of Path objects differs between systems
    paths = sorted(
        path.relative_to(PLANTVILLAGE_DIR).as_posix()
        for path in images_dir.glob("*/*")
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No images in {images_dir}: run the download step first")

    class_names = sorted({path.split("/")[1] for path in paths})
    labels = {name: index for index, name in enumerate(class_names)}

    rows = []
    for path in paths:
        _, class_name, filename = path.split("/")
        crop, disease = class_name.split("___", maxsplit=1)
        leaf_id, leaf_source = find_leaf(filename, class_name, leaf_map)
        rows.append((path, labels[class_name], class_name, crop, disease, leaf_id, leaf_source))

    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    manifest = build_manifest(load_params()["data"]["variant"])

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST_PATH, index=False, lineterminator="\n")

    id_to_name = dict(manifest[["label", "class_name"]].drop_duplicates().itertuples(index=False))
    LABELS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_FILE, "w", encoding="utf-8", newline="\n") as file:
        json.dump({str(label): id_to_name[label] for label in sorted(id_to_name)}, file, indent=2)
        file.write("\n")

    logger.success(
        f"Manifest: {len(manifest)} images, {len(id_to_name)} classes, "
        f"{manifest['leaf_id'].nunique()} leaf groups, "
        f"{(manifest['leaf_source'] == 'filename').sum()} images without a leaf-map entry"
    )


if __name__ == "__main__":
    main()
