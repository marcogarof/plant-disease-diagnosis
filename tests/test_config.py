import importlib
import sys

from plant_disease_diagnosis import config
from plant_disease_diagnosis.config import load_params


def test_load_params_reads_a_yaml_file_as_utf8(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("note: città è\nsplit:\n  seed: 7\n", encoding="utf-8")

    assert load_params(path) == {"note": "città è", "split": {"seed": 7}}


def test_project_paths_point_into_the_repository():
    assert (config.PROJ_ROOT / "pyproject.toml").is_file()
    assert config.PARAMS_FILE.is_file()
    assert config.RAW_DATA_DIR.parent == config.DATA_DIR
    assert config.LABELS_FILE.parent == config.PROCESSED_DATA_DIR


def test_project_params_describe_a_valid_split():
    params = load_params()

    assert set(params["split"]["ratios"]) == {"train", "val", "test"}
    assert sum(params["split"]["ratios"].values()) == 1.0
    assert isinstance(params["split"]["seed"], int)
    assert params["data"]["revision"]  # the dataset version must be pinned


def test_logging_setup_survives_a_missing_tqdm(monkeypatch):
    monkeypatch.setitem(sys.modules, "tqdm", None)

    importlib.reload(config)

    assert callable(config.load_params)
