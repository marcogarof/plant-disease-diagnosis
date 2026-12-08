"""Dataset, transforms, and DataLoader utilities for PlantVillage modeling."""

from collections.abc import Callable
import json
from pathlib import Path

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from plant_disease_diagnosis.config import LABELS_FILE, PROCESSED_DATA_DIR, RAW_DATA_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
EVAL_RESIZE_BY_MODEL: dict[str, int] = {
    "resnet50": 232,
    "densenet121": 256,
}
VALID_SPLITS = ("train", "val", "test")
PLANTVILLAGE_DIR = RAW_DATA_DIR / "plantvillage"


def load_labels(labels_path: Path = LABELS_FILE) -> dict[int, str]:
    """Load integer-keyed class id -> class name mapping from labels.json."""
    raw = json.loads(labels_path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def load_split_df(split: str, processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Load a precomputed split CSV (train, val, or test)."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'. Expected one of {VALID_SPLITS}.")
    csv_path = processed_dir / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split file not found: {csv_path}")
    return pd.read_csv(csv_path, keep_default_na=False)


class PlantVillageDataset(Dataset):
    """PyTorch Dataset backed by a PlantVillage split DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_root: Path = PLANTVILLAGE_DIR,
        transform: Callable | None = None,
    ) -> None:
        self.filepaths = df["filepath"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.images_root = images_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor | Image.Image, int]:
        image_path = self.images_root / self.filepaths[index]
        # PlantVillage includes an RGBA image; force RGB for 3-channel CNN inputs.
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def build_transforms(model_name: str, is_train: bool) -> transforms.Compose:
    """Build ImageNet-normalized transforms; augmentation is applied on train only."""
    if model_name not in EVAL_RESIZE_BY_MODEL:
        raise ValueError(
            f"Unsupported model '{model_name}'. Expected one of {tuple(EVAL_RESIZE_BY_MODEL)}."
        )

    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    INPUT_SIZE,
                    scale=(0.8, 1.0),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    resize_size = EVAL_RESIZE_BY_MODEL[model_name]
    return transforms.Compose(
        [
            transforms.Resize(resize_size, interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def compute_class_weights(train_df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights from the training split only."""
    counts = train_df["label"].astype(int).value_counts().reindex(range(num_classes), fill_value=0)
    if (counts <= 0).any():
        missing = counts[counts <= 0].index.tolist()
        raise ValueError(f"Training split is missing samples for class ids: {missing}")
    total = float(counts.sum())
    weights = total / (float(num_classes) * counts.to_numpy(dtype=float))
    return torch.tensor(weights, dtype=torch.float32)


def stratified_subset(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    """Select a deterministic subset preserving class coverage when possible."""
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    if len(df) <= max_samples:
        return df.reset_index(drop=True)

    num_classes = df["label"].nunique()
    if max_samples >= num_classes:
        per_class = max(1, max_samples // num_classes)
        sampled_parts = [
            group.sample(n=min(len(group), per_class), random_state=seed)
            for _, group in df.groupby("label", sort=True)
        ]
        subset = pd.concat(sampled_parts, ignore_index=True)
        if len(subset) < max_samples:
            remaining = df.drop(index=df.index.intersection(pd.concat(sampled_parts).index))
            extra_n = min(max_samples - len(subset), len(remaining))
            if extra_n > 0:
                subset = pd.concat(
                    [subset, remaining.sample(n=extra_n, random_state=seed)],
                    ignore_index=True,
                )
        return subset.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return df.sample(n=max_samples, random_state=seed).reset_index(drop=True)


def build_dataloader(
    split: str,
    model_name: str,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    max_samples: int | None = None,
    seed: int = 42,
    shuffle: bool | None = None,
) -> tuple[DataLoader, pd.DataFrame]:
    """Create a DataLoader and its underlying DataFrame for a split."""
    df = load_split_df(split)
    if max_samples is not None:
        df = stratified_subset(df, max_samples=max_samples, seed=seed)

    is_train = split == "train"
    use_shuffle = is_train if shuffle is None else shuffle
    dataset = PlantVillageDataset(df=df, transform=build_transforms(model_name, is_train=is_train))

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_kwargs: dict = {
        "batch_size": batch_size,
        "shuffle": use_shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "generator": generator if use_shuffle else None,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    return DataLoader(dataset, **loader_kwargs), df
