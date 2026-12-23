"""Generate Deepchecks Vision model reports for the PlantDoc field test split.

Evaluates the final fine-tuned checkpoint (and optionally the PlantVillage
baseline) on the held-out field test set. Model predictions are restricted to
the COMMON_LABELS classes used by the project's field evaluation, so the
Deepchecks metrics are directly comparable with reports/field_*.json.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import types
import warnings

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import torch

from plant_disease_diagnosis.config import MODEL_PATH, MODELS_DIR, REPORTS_DIR
from plant_disease_diagnosis.field.data import load_field_df
from plant_disease_diagnosis.field.split import COMMON_LABELS, IMAGES_DIR
from plant_disease_diagnosis.modeling.data import build_transforms, load_labels
from plant_disease_diagnosis.modeling.model import load_model_from_checkpoint

FINETUNED_PATH = MODELS_DIR / "finetuned.pt"
MODEL_CASES = {
    "finetuned": (FINETUNED_PATH, REPORTS_DIR / "deepchecks_model.html"),
    "baseline": (MODEL_PATH, REPORTS_DIR / "deepchecks_model_baseline.html"),
}
COMPARISON_PATH = REPORTS_DIR / "deepchecks_model_comparison.json"


def _install_compatibility_shims() -> None:
    """Patch old Deepchecks assumptions for the newer project dependency stack."""
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        from packaging.version import parse as parse_version

        pkg_resources = types.ModuleType("pkg_resources")
        pkg_resources.parse_version = parse_version
        pkg_resources.working_set = []
        sys.modules["pkg_resources"] = pkg_resources

    from sklearn.metrics import get_scorer, make_scorer, mean_absolute_error

    try:
        get_scorer("max_error")
    except ValueError:
        from sklearn.metrics._scorer import _SCORERS

        _SCORERS["max_error"] = make_scorer(mean_absolute_error, greater_is_better=False)

    from sklearn.utils import _tags
    import sklearn.base

    original_get_tags = _tags.get_tags

    def _compat_get_tags(estimator):
        if not hasattr(estimator, "__sklearn_tags__"):
            return _tags.Tags(
                estimator_type="classifier",
                target_tags=_tags.TargetTags(required=True),
                classifier_tags=_tags.ClassifierTags(),
            )
        return original_get_tags(estimator)

    _tags.get_tags = _compat_get_tags
    sklearn.base.get_tags = _compat_get_tags

    # NumPy 2 removed several aliases still used internally by Deepchecks 0.19.
    for alias, value in {
        "NINF": -np.inf,
        "PINF": np.inf,
        "NaN": np.nan,
        "Inf": np.inf,
    }.items():
        if not hasattr(np, alias):
            setattr(np, alias, value)


_install_compatibility_shims()

try:
    from deepchecks.vision import Suite, VisionData
    from deepchecks.vision.checks import (
        ConfusionMatrixReport,
        SingleDatasetPerformance,
        WeakSegmentsPerformance,
    )
except ModuleNotFoundError as error:
    raise SystemExit(
        "Deepchecks Vision dependencies are missing "
        f"({error.name}). Install them with: uv pip install pytorch-ignite "
        "opencv-python-headless scikit-image"
    ) from error


class FieldTestBatchLoader:
    """Yield PlantDoc field-test batches in the format expected by Deepchecks."""

    def __init__(self, paths: list[str], labels: list[int], predictions: np.ndarray, batch_size: int):
        self.paths = paths
        self.labels = labels
        self.predictions = predictions
        self.batch_size = batch_size

    def __iter__(self):
        for start in range(0, len(self.paths), self.batch_size):
            end = start + self.batch_size
            images = []
            for relative_path in self.paths[start:end]:
                with Image.open(IMAGES_DIR / relative_path) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    images.append(np.asarray(rgb, dtype=np.uint8))
            yield {
                "images": images,
                "labels": self.labels[start:end],
                "predictions": self.predictions[start:end],
                "image_identifiers": self.paths[start:end],
            }

    def __len__(self) -> int:
        return len(self.paths)


def load_field_test() -> tuple[list[str], list[int], dict[int, str]]:
    """Load field test paths, remapped labels, and Deepchecks label map."""
    frame = load_field_df("test")
    unknown = sorted(set(frame["label"].astype(int)) - set(COMMON_LABELS))
    if unknown:
        raise ValueError(f"Field test contains labels outside COMMON_LABELS: {unknown}")

    class_names = load_labels()
    label_to_common = {label: index for index, label in enumerate(COMMON_LABELS)}
    label_map = {index: class_names[label] for index, label in enumerate(COMMON_LABELS)}
    paths = frame["filepath"].tolist()
    labels = [label_to_common[int(label)] for label in frame["label"]]
    return paths, labels, label_map


def predict_common_classes(
    checkpoint_path: Path, paths: list[str], batch_size: int = 16
) -> np.ndarray:
    """Run CPU inference once and return probabilities over PlantDoc classes."""
    device = torch.device("cpu")
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)
    transform = build_transforms(str(checkpoint["model_name"]), is_train=False)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = []
            for relative_path in paths[start : start + batch_size]:
                with Image.open(IMAGES_DIR / relative_path) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                batch.append(transform(rgb))
            logits = model(torch.stack(batch).to(device)).float().cpu().numpy()
            chunks.append(logits[:, COMMON_LABELS])

    common_logits = np.concatenate(chunks, axis=0)
    shifted = common_logits - common_logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return (exponentials / exponentials.sum(axis=1, keepdims=True)).astype(np.float32)


_SCRIPT_BLOCK = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_PLOTLY_BUNDLE_MARKER = "plotly.js v"


def _compact_report_html(html: str) -> str:
    """Remove duplicate inline Plotly bundles from a generated report.

    Deepchecks serializes every Plotly figure with ``include_plotlyjs='require'``.
    Plotly 7 ignores that sentinel and embeds the full ~4.8 MB library in each
    figure, while Deepchecks also injects its own copy. Keep one standalone copy
    so the report stays self-contained and interactive at ~5 MB instead of ~24 MB.
    """
    bundles = [
        match
        for match in _SCRIPT_BLOCK.finditer(html)
        if _PLOTLY_BUNDLE_MARKER in match.group(0)
    ]
    if len(bundles) <= 1:
        return html

    def is_require_wrapper(match: re.Match[str]) -> bool:
        block = match.group(0)
        return 'require.undef("plotly")' in block or "require.undef('plotly')" in block

    standalone = [match for match in bundles if not is_require_wrapper(match)]
    keep = standalone[0] if standalone else bundles[0]
    remove = {match.span() for match in bundles if match is not keep}
    pieces = []
    cursor = 0
    for start, end in sorted(remove):
        pieces.append(html[cursor:start])
        cursor = end
    pieces.append(html[cursor:])
    return "".join(pieces)


def build_model_suite() -> Suite:
    """Build a model-evaluation-only Deepchecks suite (no data-drift checks)."""
    return Suite(
        "PlantDoc Model Validation",
        SingleDatasetPerformance(
            scorers={
                "Accuracy": "accuracy",
                "Macro F1": "f1_macro",
                "Precision": "precision_per_class",
                "Recall": "recall_per_class",
                "F1": "f1_per_class",
            }
        ),
        ConfusionMatrixReport(categories_to_display=len(COMMON_LABELS)),
        WeakSegmentsPerformance(n_to_show=3),
    )


def _summary_metrics(labels: list[int], predictions: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(labels)
    y_pred = predictions.argmax(axis=1)
    top3 = np.argsort(-predictions, axis=1)[:, :3]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "top3_accuracy": float((top3 == y_true[:, None]).any(axis=1).mean()),
    }


def run_case(
    name: str,
    paths: list[str],
    labels: list[int],
    label_map: dict[int, str],
    batch_size: int,
) -> dict[str, object]:
    """Run the Deepchecks model suite for one checkpoint and write its HTML report."""
    checkpoint_path, report_path = MODEL_CASES[name]
    predictions = predict_common_classes(checkpoint_path, paths, batch_size=batch_size)
    loader = FieldTestBatchLoader(paths, labels, predictions, batch_size=batch_size)
    vision_data = VisionData(
        loader,
        task_type="classification",
        label_map=label_map,
        dataset_name=f"{name} field test",
        reshuffle_data=False,
    )
    result = build_model_suite().run(vision_data, with_display=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as report_file:
        result.save_as_html(report_file, as_widget=False)
    report_path.write_text(
        _compact_report_html(report_path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )

    failures = [
        str(item.check.name())
        for item in result.results
        if type(item).__name__ == "CheckFailure"
    ]
    for failure in failures:
        print(f"[{name}] Deepchecks check failed: {failure}")
    metrics = _summary_metrics(labels, predictions)
    print(
        f"[{name}] {len(paths)} field test images | "
        f"accuracy={metrics['accuracy']:.4f} | "
        f"macro_f1={metrics['macro_f1']:.4f} | "
        f"balanced_accuracy={metrics['balanced_accuracy']:.4f} | "
        f"top3_accuracy={metrics['top3_accuracy']:.4f}"
    )
    print(f"[{name}] HTML report: {report_path}")
    return {
        "checkpoint": str(checkpoint_path.relative_to(MODELS_DIR.parent)),
        "report": str(report_path.relative_to(REPORTS_DIR.parent)),
        "metrics": metrics,
        "failed_checks": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_CASES),
        default=["finetuned", "baseline"],
        help="Checkpoints to evaluate (default: finetuned and baseline).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    paths, labels, label_map = load_field_test()
    results = {}
    for name in args.models:
        results[name] = run_case(name, paths, labels, label_map, args.batch_size)

    comparison = {
        "dataset": "data/processed/field_test.csv",
        "num_samples": len(paths),
        "evaluation_classes": len(COMMON_LABELS),
        "observed_classes": len(set(labels)),
        "models": results,
    }
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(f"Comparison summary: {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
