"""Behavioral tests for the versioned PlantVillage classifier (MFT, INV, DIR)."""

import io
import math

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pytest
import torch

from plant_disease_diagnosis.config import MODEL_PATH
from plant_disease_diagnosis.modeling.data import (
    PLANTVILLAGE_DIR,
    build_transforms,
    load_labels,
    load_split_df,
)
from plant_disease_diagnosis.modeling.model import load_model_from_checkpoint

pytestmark = pytest.mark.behavioral

KNOWN_CLASS_NAMES = (
    "Apple___Apple_scab",
    "Grape___healthy",
    "Potato___Early_blight",
    "Tomato___healthy",
)


@pytest.fixture(scope="module")
def classify():
    """Load the checkpoint once and return a batch classifier for PIL images."""
    model, checkpoint = load_model_from_checkpoint(MODEL_PATH, torch.device("cpu"))
    transform = build_transforms(checkpoint["model_name"], is_train=False)

    def _classify(images):
        batch = torch.stack([transform(image) for image in images])
        with torch.inference_mode():
            probabilities = torch.softmax(model(batch), dim=1)
            confidences, predictions = probabilities.max(dim=1)
        return predictions.tolist(), confidences.tolist()

    return _classify


@pytest.fixture(scope="module")
def known_images():
    """Return one deterministic test-set image for each known PlantVillage class."""
    labels = load_labels()
    class_ids = {name: label for label, name in labels.items()}
    test_df = load_split_df("test")
    samples = []
    for class_name in KNOWN_CLASS_NAMES:
        label = class_ids[class_name]
        row = test_df.loc[test_df["label"] == label].iloc[0]
        with Image.open(PLANTVILLAGE_DIR / row["filepath"]) as image:
            samples.append((label, image.convert("RGB").copy()))
    return samples


def _rotate_ccw(image):
    return image.rotate(10, resample=Image.Resampling.BICUBIC)


def _rotate_cw(image):
    return image.rotate(-10, resample=Image.Resampling.BICUBIC)


def _darken(image):
    return ImageEnhance.Brightness(image).enhance(0.85)


def _brighten(image):
    return ImageEnhance.Brightness(image).enhance(1.15)


def _lower_contrast(image):
    return ImageEnhance.Contrast(image).enhance(0.85)


def _higher_contrast(image):
    return ImageEnhance.Contrast(image).enhance(1.15)


def _jpeg_recompress(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=60)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


def _downsample(image):
    reduced = image.resize((128, 128), Image.Resampling.BILINEAR)
    return reduced.resize(image.size, Image.Resampling.BILINEAR)


def _apply_exif_orientation(image):
    stored = image.rotate(90, expand=True)
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    stored.save(buffer, format="JPEG", quality=95, exif=exif)
    buffer.seek(0)
    with Image.open(buffer) as rotated:
        return rotated.convert("RGB").copy()


INV_PERTURBATIONS = [
    pytest.param(_rotate_ccw, id="rotate-ccw-10"),
    pytest.param(_rotate_cw, id="rotate-cw-10"),
    pytest.param(ImageOps.mirror, id="horizontal-flip"),
    pytest.param(ImageOps.flip, id="vertical-flip"),
    pytest.param(_darken, id="darken"),
    pytest.param(_brighten, id="brighten"),
    pytest.param(_lower_contrast, id="lower-contrast"),
    pytest.param(_higher_contrast, id="higher-contrast"),
    pytest.param(_jpeg_recompress, id="jpeg-quality-60"),
    pytest.param(_downsample, id="downsample-128"),
    pytest.param(_apply_exif_orientation, id="exif-orientation"),
]


def _add_gaussian_noise(image, severity):
    pixels = np.asarray(image, dtype=np.float32)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, severity * 255.0, size=pixels.shape)
    degraded = np.clip(pixels + noise, 0.0, 255.0).astype("uint8")
    return Image.fromarray(degraded)


def _apply_gaussian_blur(image, severity):
    return image.filter(ImageFilter.GaussianBlur(radius=severity))


def _apply_central_occlusion(image, severity):
    pixels = image.copy()
    side = max(1, int(math.sqrt(pixels.width * pixels.height * severity)))
    left = (pixels.width - side) // 2
    top = (pixels.height - side) // 2
    pixels.paste((0, 0, 0), (left, top, left + side, top + side))
    return pixels


DIR_DEGRADATIONS = [
    pytest.param(
        _add_gaussian_noise,
        (0.02, 0.05, 0.10),
        id="gaussian-noise",
    ),
    pytest.param(
        _apply_gaussian_blur,
        (1, 2, 4),
        id="gaussian-blur",
    ),
    pytest.param(
        _apply_central_occlusion,
        (0.05, 0.15, 0.30),
        id="central-occlusion",
    ),
]


def test_mft_known_images_are_classified_correctly(classify, known_images):
    expected_labels = [label for label, _ in known_images]
    images = [image for _, image in known_images]

    predictions, _ = classify(images)

    assert predictions == expected_labels


@pytest.mark.parametrize("perturbation", INV_PERTURBATIONS)
def test_inv_label_preserving_perturbation_keeps_prediction(classify, known_images, perturbation):
    expected_labels = [label for label, _ in known_images]
    perturbed = [perturbation(image) for _, image in known_images]

    predictions, _ = classify(perturbed)

    assert predictions == expected_labels


@pytest.mark.parametrize(("degradation", "severities"), DIR_DEGRADATIONS)
def test_dir_increasing_degradation_reduces_confidence(
    classify, known_images, degradation, severities
):
    images = [image for _, image in known_images]
    mean_confidences = []
    for severity in severities:
        _, confidences = classify([degradation(image, severity) for image in images])
        mean_confidences.append(sum(confidences) / len(confidences))

    assert mean_confidences[0] > mean_confidences[1] > mean_confidences[2]
