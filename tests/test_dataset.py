import json
import zipfile

import pytest

from plant_disease_diagnosis import dataset
from plant_disease_diagnosis.dataset import LEAF_MAP_NAME, extract_variant


def _make_archive(path, names):
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, "x")
    return path


GOOD_NAMES = [
    "raw/color/Apple___healthy/a.jpg",
    "raw/color/Apple___scab/b.jpg",
    "raw/grayscale/Apple___healthy/a.jpg",
    "raw/color/Apple___healthy/",  # a folder entry
]


def test_extract_keeps_only_the_requested_variant(tmp_path):
    archive = _make_archive(tmp_path / "data.zip", GOOD_NAMES)
    destination = tmp_path / "out"

    count = extract_variant(archive, "color", destination)

    assert count == 2
    assert (destination / "color" / "Apple___healthy" / "a.jpg").is_file()
    assert (destination / "color" / "Apple___scab" / "b.jpg").is_file()
    assert not (destination / "grayscale").exists()


def test_extract_fails_when_the_variant_is_missing(tmp_path):
    archive = _make_archive(tmp_path / "data.zip", GOOD_NAMES)

    with pytest.raises(ValueError, match="No files found"):
        extract_variant(archive, "segmented", tmp_path / "out")


def test_extract_refuses_paths_that_leave_the_destination(tmp_path):
    archive = _make_archive(tmp_path / "data.zip", ["raw/color/../../evil.txt"])

    with pytest.raises(ValueError, match="Unsafe path"):
        extract_variant(archive, "color", tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_main_downloads_a_pinned_revision_and_starts_from_an_empty_folder(tmp_path, monkeypatch):
    archive = _make_archive(tmp_path / "data.zip", GOOD_NAMES)
    leaf_map = tmp_path / "leaf-map.json"
    leaf_map.write_text(json.dumps({"img": ["leaf"]}), encoding="utf-8")
    target = tmp_path / "plantvillage"
    target.mkdir()
    (target / "stale.txt").write_text("left by a previous run", encoding="utf-8")

    calls = []

    def fake_download(filename, **kwargs):
        calls.append((filename, kwargs))
        return str(archive if filename == "data.zip" else leaf_map)

    params = {"data": {"source": "owner/name", "revision": "abc123", "variant": "color"}}
    monkeypatch.setattr(dataset, "hf_hub_download", fake_download)
    monkeypatch.setattr(dataset, "PLANTVILLAGE_DIR", target)
    monkeypatch.setattr(dataset, "load_params", lambda: params)

    dataset.main()

    assert [name for name, _ in calls] == ["data.zip", f"leaf_grouping/{LEAF_MAP_NAME}"]
    for _, kwargs in calls:
        assert kwargs == {"repo_id": "owner/name", "repo_type": "dataset", "revision": "abc123"}
    assert not (target / "stale.txt").exists()
    assert (target / "color" / "Apple___scab" / "b.jpg").is_file()
    assert json.loads((target / LEAF_MAP_NAME).read_text(encoding="utf-8")) == {"img": ["leaf"]}
