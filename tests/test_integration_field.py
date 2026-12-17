"""Run the PlantDoc data stages on a tiny synthetic copy of the dataset."""

from functools import partial
import io
import json

import pandas as pd
from PIL import Image
import pytest

from plant_disease_diagnosis.field import data, download, split
from plant_disease_diagnosis.modeling.data import build_transforms, load_labels

SPLIT_NAMES = ("train", "val", "test")
PARAMS = {"field_data": {"val_ratio": 0.15}, "split": {"seed": 42}}
LABEL_NAMES = {"0": "Apple___scab", "37": "Tomato___healthy"}


def _png(color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _rows(class_name: str, shade: int, partition: str, count: int):
    return [
        (class_name, {"bytes": _png((shade, index * 10, 5)), "path": None}, partition)
        for index in range(count)
    ]


def _write_plantdoc(root, extra_rows=()):
    rows = []
    for shade, class_name in ((50, "Apple Scab Leaf"), (150, "Tomato leaf")):
        rows += _rows(class_name, shade, "train", 20)
        rows += _rows(class_name, shade + 1, "test", 5)
    # An official-test image repeated in train, and a train image repeated twice
    rows.append(_rows("Apple Scab Leaf", 51, "test", 1)[0][:2] + ("train",))
    rows.append(_rows("Tomato leaf", 150, "train", 1)[0])
    rows += list(extra_rows)
    folder = root / "plantdoc" / "data"
    folder.mkdir(parents=True)
    pd.DataFrame(rows, columns=["class_label", "image", "split"]).to_parquet(folder / "p.parquet")


def _prepare(root, monkeypatch, extra_rows=()):
    _write_plantdoc(root, extra_rows)
    processed = root / "processed"
    processed.mkdir()
    labels = processed / "labels.json"
    labels.write_text(json.dumps(LABEL_NAMES), encoding="utf-8")

    monkeypatch.setattr(split, "PLANTDOC_DIR", root / "plantdoc")
    monkeypatch.setattr(split, "IMAGES_DIR", root / "images")
    monkeypatch.setattr(split, "PROCESSED_DATA_DIR", processed)
    monkeypatch.setattr(split, "load_params", lambda: PARAMS)
    monkeypatch.setattr(split, "load_labels", partial(load_labels, labels))
    monkeypatch.setattr(data, "PROCESSED_DATA_DIR", processed)
    monkeypatch.setattr(data, "IMAGES_DIR", root / "images")
    return processed


def test_split_stage_writes_leakage_free_files(tmp_path, monkeypatch):
    processed = _prepare(tmp_path, monkeypatch)

    split.main()

    parts = {name: pd.read_csv(processed / f"field_{name}.csv") for name in SPLIT_NAMES}
    hashes = {name: set(part["filepath"]) for name, part in parts.items()}
    assert not hashes["train"] & hashes["val"]
    assert not hashes["train"] & hashes["test"]
    assert not hashes["val"] & hashes["test"]
    assert len(parts["test"]) == 10  # the official test, untouched
    assert len(parts["val"]) == 6  # 15% of 20 images in each of the two classes
    assert len(parts["train"]) == 34
    assert all(
        (tmp_path / "images" / path).is_file()
        for part in parts.values()
        for path in part["filepath"]
    )


def test_split_files_use_the_plantvillage_labels(tmp_path, monkeypatch):
    processed = _prepare(tmp_path, monkeypatch)

    split.main()

    train = pd.read_csv(processed / "field_train.csv")
    assert list(train.columns) == ["filepath", "label", "class_name"]
    assert set(train["label"]) == {0, 37}
    assert set(train["label"]) <= set(split.COMMON_LABELS)
    names = train.drop_duplicates("label").set_index("label")["class_name"].to_dict()
    assert names == {0: "Apple___scab", 37: "Tomato___healthy"}


def test_field_images_can_be_loaded_for_training(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    split.main()

    images = data.field_dataset("val", build_transforms("resnet50", is_train=False))
    image, label = images[0]

    assert len(images) == 6
    assert image.shape == (3, 224, 224)
    assert label in (0, 37)


def test_split_stage_stops_on_an_unmapped_class(tmp_path, monkeypatch):
    extra = _rows("Mystery plant", 200, "train", 2)
    _prepare(tmp_path, monkeypatch, extra)

    with pytest.raises(ValueError, match="Unmapped PlantDoc classes"):
        split.main()


def test_split_stage_asks_for_the_download_when_data_is_missing(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    (tmp_path / "plantdoc" / "data" / "p.parquet").unlink()

    with pytest.raises(FileNotFoundError, match="No parquet files"):
        split.main()


def test_download_stage_keeps_only_the_pinned_parquet_files(tmp_path, monkeypatch):
    target = tmp_path / "plantdoc"
    calls = {}

    def fake_snapshot(**kwargs):
        calls.update(kwargs)
        (target / ".cache").mkdir(parents=True)
        (target / ".cache" / "timestamp").write_text("changes on every download")

    params = {"field_data": {"source": "owner/plantdoc", "revision": "rev1"}}
    monkeypatch.setattr(download, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(download, "PLANTDOC_DIR", target)
    monkeypatch.setattr(download, "load_params", lambda: params)

    download.main()

    assert calls["repo_id"] == "owner/plantdoc"
    assert calls["revision"] == "rev1"
    assert calls["allow_patterns"] == ["data/*.parquet"]
    assert not (target / ".cache").exists()
