import json
from pathlib import Path

import pytest

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
MIN_ACCURACY = 0.95
MIN_MACRO_F1 = 0.93


@pytest.fixture(scope="module")
def versioned_test_metrics():
    selection = json.loads((REPORTS_DIR / "selection.json").read_text(encoding="utf-8"))
    return selection["test_metrics"]


def test_versioned_model_accuracy_meets_target(versioned_test_metrics):
    accuracy = versioned_test_metrics["accuracy"]

    assert accuracy >= MIN_ACCURACY, (
        f"Versioned model accuracy {accuracy:.4f} is below the target {MIN_ACCURACY:.2f}"
    )


def test_versioned_model_macro_f1_meets_target(versioned_test_metrics):
    macro_f1 = versioned_test_metrics["macro_f1"]

    assert macro_f1 >= MIN_MACRO_F1, (
        f"Versioned model macro-F1 {macro_f1:.4f} is below the target {MIN_MACRO_F1:.2f}"
    )
