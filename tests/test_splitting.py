import pandas as pd
import pytest

from plant_disease_diagnosis import splitting
from plant_disease_diagnosis.splitting import SPLITS, assign_splits

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _manifest() -> pd.DataFrame:
    # Two classes, 40 leaves each; a leaf has 1 to 3 images
    rows = []
    for label, class_name in enumerate(("A___healthy", "B___rust")):
        for leaf in range(40):
            leaf_id = f"{class_name}:::leaf{leaf}"
            rows += [(label, class_name, leaf_id)] * (1 + leaf % 3)
    return pd.DataFrame(rows, columns=["label", "class_name", "leaf_id"])


def test_every_image_gets_a_valid_split():
    manifest = _manifest()
    assigned = assign_splits(manifest, RATIOS, seed=42)

    assert len(assigned) == len(manifest)
    assert assigned.index.equals(manifest.index)
    assert assigned.notna().all()
    assert set(assigned) <= set(SPLITS)


def test_no_leaf_is_divided_between_splits():
    manifest = _manifest()
    manifest["split"] = assign_splits(manifest, RATIOS, seed=42)

    assert (manifest.groupby("leaf_id")["split"].nunique() == 1).all()


def test_every_class_appears_in_every_split():
    manifest = _manifest()
    manifest["split"] = assign_splits(manifest, RATIOS, seed=42)

    for _, rows in manifest.groupby("class_name"):
        assert set(rows["split"]) == set(SPLITS)


def test_shares_are_close_to_the_ratios():
    shares = assign_splits(_manifest(), RATIOS, seed=42).value_counts(normalize=True)

    for name in SPLITS:
        assert shares[name] == pytest.approx(RATIOS[name], abs=0.05)


def test_split_is_deterministic_for_a_seed():
    first = assign_splits(_manifest(), RATIOS, seed=42)
    second = assign_splits(_manifest(), RATIOS, seed=42)
    other = assign_splits(_manifest(), RATIOS, seed=7)

    assert first.equals(second)
    assert not first.equals(other)


def test_ratios_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        assign_splits(_manifest(), {"train": 0.7, "val": 0.2, "test": 0.2}, seed=42)


def test_ratios_must_name_every_split():
    with pytest.raises(ValueError, match="sum to 1"):
        assign_splits(_manifest(), {"train": 0.8, "val": 0.2}, seed=42)


def test_a_leaf_with_two_classes_is_rejected():
    manifest = pd.DataFrame(
        {"class_name": ["A___healthy", "B___rust"], "leaf_id": ["same-leaf", "same-leaf"]}
    )

    with pytest.raises(ValueError, match="more than one class"):
        assign_splits(manifest, RATIOS, seed=42)


def test_main_writes_one_csv_per_split(tmp_path, monkeypatch):
    manifest = _manifest()
    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    monkeypatch.setattr(splitting, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(splitting, "PROCESSED_DATA_DIR", tmp_path / "processed")
    monkeypatch.setattr(
        splitting, "load_params", lambda: {"split": {"ratios": RATIOS, "seed": 42}}
    )

    splitting.main()

    parts = {name: pd.read_csv(tmp_path / "processed" / f"{name}.csv") for name in SPLITS}
    assert sum(len(part) for part in parts.values()) == len(manifest)
    assert not set(parts["train"].leaf_id) & set(parts["val"].leaf_id)
    assert not set(parts["train"].leaf_id) & set(parts["test"].leaf_id)
    assert not set(parts["val"].leaf_id) & set(parts["test"].leaf_id)
