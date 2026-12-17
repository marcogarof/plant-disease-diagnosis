import json

import pytest

from plant_disease_diagnosis import features
from plant_disease_diagnosis.features import COLUMNS, build_manifest, find_leaf, image_key

LEAF_MAP = {
    "img 1": ["leaf-1"],
    "img 2": ["Apple___healthy:::leaf-2", "Apple___scab:::leaf-2"],
}


def _make_dataset(tmp_path, monkeypatch):
    """Create a tiny PlantVillage tree and point the module to it."""
    root = tmp_path / "plantvillage"
    files = {
        "Apple___healthy": ["u1___Img 1.JPG"],
        "Apple___scab": ["u2___Img 2.jpg", "u3___Img 3 copy.jpg", "notes.txt"],
    }
    for class_name, names in files.items():
        (root / "color" / class_name).mkdir(parents=True)
        for name in names:
            (root / "color" / class_name / name).touch()
    (root / "leaf-map.json").write_text(json.dumps(LEAF_MAP), encoding="utf-8")
    monkeypatch.setattr(features, "PLANTVILLAGE_DIR", root)
    return root


@pytest.mark.parametrize(
    ("filename", "key"),
    [
        ("uuid___FREC_Scab 3335.JPG", "frec_scab 3335"),
        ("uuid___Rust 1234 copy.jpg", "rust 1234"),
        ("uuid___Img 1_final_masked.jpg", "img 1"),
        ("Img 5.png", "img 5"),
    ],
)
def test_image_key_follows_the_dataset_loading_rule(filename, key):
    assert image_key(filename) == key


def test_find_leaf_uses_the_only_candidate():
    assert find_leaf("u___Img 1.JPG", "Apple___healthy", LEAF_MAP) == ("leaf-1", "map")


def test_find_leaf_picks_the_candidate_of_the_right_class():
    leaf = find_leaf("u___Img 2.JPG", "Apple___scab", LEAF_MAP)

    assert leaf == ("Apple___scab:::leaf-2", "map")


def test_find_leaf_falls_back_to_the_file_name():
    unknown = find_leaf("u___Img 9.JPG", "Apple___scab", LEAF_MAP)
    no_class_match = find_leaf("u___Img 2.JPG", "Apple___rust", LEAF_MAP)

    assert unknown == ("Apple___scab:::file:img 9", "filename")
    assert no_class_match == ("Apple___rust:::file:img 2", "filename")


def test_same_file_name_in_two_classes_gives_two_leaves():
    first = find_leaf("u___Img 9.JPG", "Apple___scab", {})
    second = find_leaf("u___Img 9.JPG", "Apple___healthy", {})

    assert first[0] != second[0]


def test_manifest_lists_every_image_in_a_stable_order(tmp_path, monkeypatch):
    _make_dataset(tmp_path, monkeypatch)
    manifest = build_manifest("color")

    assert list(manifest.columns) == COLUMNS
    assert manifest["filepath"].tolist() == [
        "color/Apple___healthy/u1___Img 1.JPG",
        "color/Apple___scab/u2___Img 2.jpg",
        "color/Apple___scab/u3___Img 3 copy.jpg",
    ]
    assert manifest["label"].tolist() == [0, 1, 1]
    assert manifest["crop"].unique().tolist() == ["Apple"]
    assert manifest["disease"].tolist() == ["healthy", "scab", "scab"]


def test_manifest_records_where_each_leaf_comes_from(tmp_path, monkeypatch):
    _make_dataset(tmp_path, monkeypatch)
    manifest = build_manifest("color")

    assert manifest["leaf_id"].tolist() == [
        "leaf-1",
        "Apple___scab:::leaf-2",
        "Apple___scab:::file:img 3",
    ]
    assert manifest["leaf_source"].tolist() == ["map", "map", "filename"]


def test_manifest_without_images_asks_for_the_download(tmp_path, monkeypatch):
    root = _make_dataset(tmp_path, monkeypatch)

    with pytest.raises(FileNotFoundError, match="download"):
        build_manifest("missing-variant")
    assert root.exists()


def test_main_writes_the_manifest_and_the_label_map(tmp_path, monkeypatch):
    _make_dataset(tmp_path, monkeypatch)
    monkeypatch.setattr(features, "MANIFEST_PATH", tmp_path / "interim" / "manifest.csv")
    monkeypatch.setattr(features, "LABELS_FILE", tmp_path / "processed" / "labels.json")
    monkeypatch.setattr(features, "load_params", lambda: {"data": {"variant": "color"}})

    features.main()

    labels_text = (tmp_path / "processed" / "labels.json").read_text(encoding="utf-8")
    assert json.loads(labels_text) == {"0": "Apple___healthy", "1": "Apple___scab"}
    assert labels_text.endswith("\n")
    assert len((tmp_path / "interim" / "manifest.csv").read_text().splitlines()) == 4
