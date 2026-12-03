"""Split the manifest into train/val/test, by leaf and stratified by class."""

import math
import random

from loguru import logger
import pandas as pd

from plant_disease_diagnosis.config import PROCESSED_DATA_DIR, load_params
from plant_disease_diagnosis.features import MANIFEST_PATH

SPLITS = ("train", "val", "test")


def assign_splits(manifest: pd.DataFrame, ratios: dict[str, float], seed: int) -> pd.Series:
    """Return the split of every row.

    Within each class the leaves are shuffled and laid end to end; each leaf goes
    to the split in which its middle image falls. All the images of a leaf stay
    together, so the image shares are close to the ratios but not exact.
    """
    if set(ratios) != set(SPLITS) or not math.isclose(sum(ratios.values()), 1.0):
        raise ValueError(f"Ratios must be given for {SPLITS} and sum to 1, got {ratios}")
    if (manifest.groupby("leaf_id")["class_name"].nunique() > 1).any():
        raise ValueError("A leaf_id spans more than one class")

    rng = random.Random(seed)
    leaf_split: dict[str, str] = {}
    for _, rows in manifest.groupby("class_name", sort=True):
        sizes = rows["leaf_id"].value_counts().to_dict()
        leaves = sorted(sizes)
        rng.shuffle(leaves)

        done = 0
        for leaf in leaves:
            middle = (done + sizes[leaf] / 2) / len(rows)
            if middle < ratios["train"]:
                leaf_split[leaf] = "train"
            elif middle < ratios["train"] + ratios["val"]:
                leaf_split[leaf] = "val"
            else:
                leaf_split[leaf] = "test"
            done += sizes[leaf]

    return manifest["leaf_id"].map(leaf_split)


def main() -> None:
    split = load_params()["split"]
    manifest = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
    assigned = assign_splits(manifest, split["ratios"], split["seed"])

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        part = manifest[assigned == name]
        part.to_csv(PROCESSED_DATA_DIR / f"{name}.csv", index=False, lineterminator="\n")
        logger.success(
            f"{name}: {len(part)} images ({len(part) / len(manifest):.1%}), "
            f"{part['leaf_id'].nunique()} leaf groups, {part['label'].nunique()} classes"
        )


if __name__ == "__main__":
    main()
