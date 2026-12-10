"""Datasets and transforms for field images."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from plant_disease_diagnosis.config import PROCESSED_DATA_DIR
from plant_disease_diagnosis.field.split import IMAGES_DIR
from plant_disease_diagnosis.modeling.data import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE


class ImageDataset(Dataset):
    """Images listed in a split DataFrame, with the EXIF orientation applied."""

    def __init__(self, df: pd.DataFrame, root: Path, transform: Callable) -> None:
        self.filepaths = df["filepath"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.root / self.filepaths[index]) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")
        return self.transform(image), self.labels[index]


def load_field_df(split: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DATA_DIR / f"field_{split}.csv")


def field_dataset(split: str, transform: Callable, max_samples: int | None = None) -> ImageDataset:
    df = load_field_df(split)
    if max_samples is not None:
        df = df.sample(n=min(max_samples, len(df)), random_state=0)
    return ImageDataset(df, IMAGES_DIR, transform)


def strong_train_transform() -> transforms.Compose:
    """Augmentation that imitates framing, light and focus of field photos."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.3),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
