"""Run the PlantVillage data stages one after the other on a tiny synthetic dataset."""

import io
import json
import zipfile

import pandas as pd
from PIL import Image
import pytest
from torch.utils.data import DataLoader

from plant_disease_diagnosis import dataset, features, splitting
from plant_disease_diagnosis.modeling.data import (
    PlantVillageDataset,
    build_transforms,
    compute_class_weights,
    load_labels,
    load_split_df,
)

CLASSES = ["Apple___healthy", "Apple___scab", "Tomato___healthy"]
LEAVES_PER_CLASS = 10
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
PARAMS = {
    "data": {"source": "owner/name", "revision": "abc123", "variant": "color"},
    "split": {"seed": 42, "ratios": RATIOS},
}


def _image(mode: str, color, image_format: str) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, (16, 16), color).save(buffer, format=image_format)
    return buffer.getvalue()


def _write_sources(root):
    """Write a Hugging Face style archive and its leaf map; every leaf has two photos."""
    leaf_map = {}
    archive_path = root / "data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for label, class_name in enumerate(CLASSES):
            for leaf in range(LEAVES_PER_CLASS):
                for suffix in "ab":
                    key = f"{label}x{leaf}{suffix}"
                    leaf_map[key] = [f"leaf-{label}-{leaf}"]
                    # One image is RGBA, as in the real dataset
                    rgba = (label, leaf, suffix) == (0, 0, "b")
                    name = f"raw/color/{class_name}/id___{key}.{'png' if rgba else 'jpg'}"
                    data = (
                        _image("RGBA", (10, 200, 30, 128), "PNG")
                        if rgba
                        else _image("RGB", (label * 60, leaf * 20, 100), "JPEG")
                    )
                    archive.writestr(name, data)
    map_path = root / "leaf-map.json"
    map_path.write_text(json.dumps(leaf_map), encoding="utf-8")
    return archive_path, map_path


def _run_pipeline(root, monkeypatch):
    """Execute download, manifest and split with their real code, on files under root."""
    root.mkdir(parents=True)
    archive, leaf_map = _write_sources(root)
    raw, interim, processed = root / "raw", root / "interim", root / "processed"
    manifest = interim / "manifest.csv"

    def fake_download(filename, **_):
        return str(archive if filename == "data.zip" else leaf_map)

    monkeypatch.setattr(dataset, "hf_hub_download", fake_download)
    for module in (dataset, features, splitting):
        monkeypatch.setattr(module, "load_params", lambda: PARAMS)
    for module in (dataset, features):
        monkeypatch.setattr(module, "PLANTVILLAGE_DIR", raw)
    monkeypatch.setattr(features, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(features, "LABELS_FILE", processed / "labels.json")
    monkeypatch.setattr(splitting, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(splitting, "PROCESSED_DATA_DIR", processed)

    dataset.main()
    features.main()
    splitting.main()
    return raw, manifest, processed


def _read_splits(processed):
    return {
        name: pd.read_csv(processed / f"{name}.csv", keep_default_na=False)
        for name in splitting.SPLITS
    }


def test_stages_hand_over_consistent_artifacts(tmp_path, monkeypatch):
    raw, manifest_path, processed = _run_pipeline(tmp_path / "run", monkeypatch)
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    splits = _read_splits(processed)
    expected_images = len(CLASSES) * LEAVES_PER_CLASS * 2

    assert len(manifest) == expected_images
    assert all((raw / path).is_file() for path in manifest["filepath"])
    # The three split files together are the manifest, with nothing lost or repeated
    parts = pd.concat(splits.values())
    assert sorted(parts["filepath"]) == sorted(manifest["filepath"])
    assert set(parts["leaf_source"]) == {"map"}


def test_no_leaf_crosses_the_split_files(tmp_path, monkeypatch):
    _, _, processed = _run_pipeline(tmp_path / "run", monkeypatch)
    splits = _read_splits(processed)

    train, val, test = (set(splits[name]["leaf_id"]) for name in ("train", "val", "test"))
    assert not train & val
    assert not train & test
    assert not val & test
    for part in splits.values():
        assert set(part["class_name"]) == set(CLASSES)


def test_labels_file_matches_the_manifest(tmp_path, monkeypatch):
    _, manifest_path, processed = _run_pipeline(tmp_path / "run", monkeypatch)
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    labels = load_labels(processed / "labels.json")

    assert labels == dict(enumerate(sorted(CLASSES)))
    pairs = manifest[["label", "class_name"]].drop_duplicates()
    assert {row.label: row.class_name for row in pairs.itertuples()} == labels


def test_two_runs_give_identical_files(tmp_path, monkeypatch):
    _, first_manifest, first_processed = _run_pipeline(tmp_path / "first", monkeypatch)
    _, second_manifest, second_processed = _run_pipeline(tmp_path / "second", monkeypatch)

    assert first_manifest.read_bytes() == second_manifest.read_bytes()
    for name in ("train.csv", "val.csv", "test.csv", "labels.json"):
        assert (first_processed / name).read_bytes() == (second_processed / name).read_bytes()


def test_rerunning_the_download_replaces_the_previous_files(tmp_path, monkeypatch):
    raw, _, _ = _run_pipeline(tmp_path / "run", monkeypatch)
    stale = raw / "color" / "Apple___scab" / "stale.jpg"
    stale.write_bytes(b"left by an earlier run")

    dataset.main()
    features.main()

    assert not stale.exists()
    assert len(pd.read_csv(tmp_path / "run" / "interim" / "manifest.csv")) == 60


def test_split_files_can_be_read_by_the_image_loader(tmp_path, monkeypatch):
    raw, _, processed = _run_pipeline(tmp_path / "run", monkeypatch)
    labels = load_labels(processed / "labels.json")
    frames = [load_split_df(name, processed_dir=processed) for name in splitting.SPLITS]
    everything = pd.concat(frames, ignore_index=True)
    images = PlantVillageDataset(
        everything, images_root=raw, transform=build_transforms("resnet50", is_train=False)
    )

    seen = 0
    for batch, targets in DataLoader(images, batch_size=16):
        # Includes the RGBA image, which must come out with three channels
        assert batch.shape[1:] == (3, 224, 224)
        assert set(targets.tolist()) <= set(labels)
        seen += len(targets)
    assert seen == len(everything)


def test_train_split_supports_class_weights(tmp_path, monkeypatch):
    _, _, processed = _run_pipeline(tmp_path / "run", monkeypatch)
    train = load_split_df("train", processed_dir=processed)

    weights = compute_class_weights(train, num_classes=len(CLASSES))

    assert weights.shape == (len(CLASSES),)
    assert (weights > 0).all()


def test_loader_rejects_a_split_that_was_not_produced(tmp_path):
    with pytest.raises(FileNotFoundError, match="Split file not found"):
        load_split_df("val", processed_dir=tmp_path)
