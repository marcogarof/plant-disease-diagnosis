"""Extract PlantDoc images and write leakage-free train/val/test CSVs."""

import hashlib
import shutil

from loguru import logger
import pandas as pd

from plant_disease_diagnosis.config import (
    EXTERNAL_DATA_DIR,
    PROCESSED_DATA_DIR,
    load_params,
)
from plant_disease_diagnosis.modeling.data import load_labels

PLANTDOC_DIR = EXTERNAL_DATA_DIR / "plantdoc"
IMAGES_DIR = EXTERNAL_DATA_DIR / "plantdoc_images"

# PlantDoc class name -> PlantVillage label id
CLASS_MAP = {
    "Apple Scab Leaf": 0,
    "Apple leaf": 3,
    "Apple rust leaf": 2,
    "Bell_pepper leaf": 19,
    "Bell_pepper leaf spot": 18,
    "Blueberry leaf": 4,
    "Cherry leaf": 6,
    "Corn Gray leaf spot": 7,
    "Corn leaf blight": 9,
    "Corn rust leaf": 8,
    "Peach leaf": 17,
    "Potato leaf early blight": 20,
    "Potato leaf late blight": 21,
    "Raspberry leaf": 23,
    "Soyabean leaf": 24,
    "Squash Powdery mildew leaf": 25,
    "Strawberry leaf": 27,
    "Tomato Early blight leaf": 29,
    "Tomato Septoria leaf spot": 32,
    "Tomato leaf": 37,
    "Tomato leaf bacterial spot": 28,
    "Tomato leaf late blight": 30,
    "Tomato leaf mosaic virus": 36,
    "Tomato leaf yellow virus": 35,
    "Tomato mold leaf": 31,
    "Tomato two spotted spider mites leaf": 33,
    "grape leaf": 14,
    "grape leaf black rot": 11,
}
COMMON_LABELS = sorted(set(CLASS_MAP.values()))


def assign_splits(df: pd.DataFrame, val_ratio: float, seed: int) -> dict[str, pd.DataFrame]:
    """Keep the official test; split the official train without duplicates or conflicts."""
    test = df[df["split"] == "test"]
    labels_per_image = df.groupby("md5")["label"].nunique()
    conflicting = labels_per_image[labels_per_image > 1].index

    pool = df[
        (df["split"] == "train") & ~df["md5"].isin(test["md5"]) & ~df["md5"].isin(conflicting)
    ].drop_duplicates("md5")

    val_index = []
    for _, group in pool.groupby("label", sort=True):
        val_index += group.sample(
            n=round(len(group) * val_ratio), random_state=seed
        ).index.tolist()

    return {"train": pool.drop(index=val_index), "val": pool.loc[val_index], "test": test}


def main() -> None:
    params = load_params()
    files = sorted((PLANTDOC_DIR / "data").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {PLANTDOC_DIR / 'data'}")
    df = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)

    unknown = set(df["class_label"]) - set(CLASS_MAP)
    if unknown:
        raise ValueError(f"Unmapped PlantDoc classes: {sorted(unknown)}")

    # Name files by content hash: original names contain characters invalid on Windows
    if IMAGES_DIR.exists():
        shutil.rmtree(IMAGES_DIR)
    IMAGES_DIR.mkdir(parents=True)
    hashes = []
    for image in df["image"]:
        digest = hashlib.md5(image["bytes"]).hexdigest()
        (IMAGES_DIR / f"{digest}.img").write_bytes(image["bytes"])
        hashes.append(digest)

    df = df.assign(md5=hashes, label=df["class_label"].map(CLASS_MAP))
    df["filepath"] = df["md5"] + ".img"
    class_names = load_labels()
    df["class_name"] = df["label"].map(class_names)

    splits = assign_splits(
        df, float(params["field_data"]["val_ratio"]), int(params["split"]["seed"])
    )
    for name, part in splits.items():
        path = PROCESSED_DATA_DIR / f"field_{name}.csv"
        part[["filepath", "label", "class_name"]].to_csv(path, index=False, lineterminator="\n")
        logger.success(f"{name}: {len(part)} images -> {path}")


if __name__ == "__main__":
    main()
