"""Raw-text deterministic adapter over the strict-split deployment bundles.

The adapter is intentionally thin. It does **not** re-run feature selection,
refit preprocessing or retrain anything. It:

1. extracts the documented fingerprint features from raw text with the existing
   ``detection.text_features.extract_features_for_text`` bridge (same
   stylometric / writeprints / GLTR / watermark extractors),
2. reindexes the values to the *saved* ordered feature list,
3. applies the saved train-only median imputation and standardisation,
4. scores the saved XGBoost estimator and returns the positive-class
   probability.

Only the bundles produced by the authorized strict refit in
``scripts/refit_deterministic_strict.py`` are loadable. The incompatible
shipped ``models/deterministic/best_model.pkl`` is never referenced here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.inference.artifacts import DETERMINISTIC_DEPLOYMENT, sha256_file
from backend.inference.features import (
    DEFAULT_CONFIG_NAME,
    FeatureExtractionError,
    extract_document_with_tables,
    feature_values,
)
from backend.services.tasks import TaskSpec, task_spec
from detection.predictor import DeterministicDetector
from detection.train_models import positive_probability


class DeterministicUnavailable(RuntimeError):
    """The deployment bundle or one of its sidecars is missing."""


class DeterministicError(RuntimeError):
    """Raw text could not be turned into a verified deterministic prediction."""


@dataclass(frozen=True)
class DeterministicPrediction:
    """A deterministic branch prediction for one task."""

    task: str
    probability: float
    label: int
    class_names: tuple[str, str]
    feature_count: int
    missing_feature_count: int
    model_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "probability": self.probability,
            "label": self.label,
            "class_names": list(self.class_names),
            "feature_count": self.feature_count,
            "missing_feature_count": self.missing_feature_count,
            "model_name": self.model_name,
        }


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DeterministicUnavailable(f"missing deterministic artifact: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DeterministicError(f"invalid JSON in {path}: {exc}") from exc


class DeterministicAdapter:
    """Load one strict-split deterministic bundle and score raw text with it."""

    def __init__(
        self,
        task: str,
        *,
        bundle_dir: Path | None = None,
        config_name: str = DEFAULT_CONFIG_NAME,
        verify_hashes: bool = True,
    ) -> None:
        spec: TaskSpec = task_spec(task)
        self.task = spec.name
        self.spec = spec
        self.config_name = config_name
        self.bundle_dir = Path(bundle_dir) if bundle_dir else DETERMINISTIC_DEPLOYMENT / self.task

        manifest_path = self.bundle_dir / "manifest.json"
        self.manifest = _load_json(manifest_path)
        if self.manifest.get("task") != self.task:
            raise DeterministicError(
                f"bundle at {self.bundle_dir} is for task "
                f"{self.manifest.get('task')!r}, not {self.task!r}"
            )

        self.bundle_path = self.bundle_dir / "bundle.pkl"
        if not self.bundle_path.exists():
            raise DeterministicUnavailable(f"missing deterministic bundle: {self.bundle_path}")
        if verify_hashes:
            recorded = str(self.manifest.get("bundle_sha256", ""))
            actual = sha256_file(self.bundle_path)
            if recorded and recorded != actual:
                raise DeterministicError(
                    f"{self.task}: bundle SHA-256 mismatch (recorded {recorded}, got {actual})"
                )

        self.detector = DeterministicDetector.load(self.bundle_path)
        self.feature_names = self.detector.feature_names
        recorded_features = list(self.manifest.get("feature_names", []))
        if recorded_features != self.feature_names:
            raise DeterministicError(
                f"{self.task}: bundle feature order does not match its manifest"
            )

        class_names = tuple(self.manifest.get("class_names", ()))
        if class_names != tuple(self.spec.class_names):
            raise DeterministicError(
                f"{self.task}: bundle class mapping {class_names} does not match "
                f"the task registry {self.spec.class_names}"
            )
        self.class_names = class_names
        self.positive_class_index = int(self.manifest.get("positive_class_index", 1))
        if self.positive_class_index != self.spec.positive_class:
            raise DeterministicError(
                f"{self.task}: positive class index does not match the task registry"
            )

    # ------------------------------------------------------------------ #
    # prediction
    # ------------------------------------------------------------------ #
    def predict(self, text: str) -> DeterministicPrediction:
        prediction, _ = self.predict_with_evidence(text)
        return prediction

    def predict_with_evidence(
        self, text: str
    ) -> tuple[DeterministicPrediction, dict[str, Any]]:
        """Score the text and also return the raw feature bundle it was built from.

        The bundle is the exact set of tables the deterministic branch consumed,
        so callers can summarise fingerprint/watermark evidence without running
        feature extraction a second time.
        """

        if not isinstance(text, str) or not text.strip():
            raise DeterministicError("text is empty")
        try:
            bundle = extract_document_with_tables(text, self.config_name)
            features = feature_values(bundle["tables"], self.feature_names)
        except FeatureExtractionError as exc:
            raise DeterministicError(f"feature extraction failed: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - surfaced as a clear adapter error
            raise DeterministicError(f"feature extraction failed: {exc}") from exc

        frame = pd.DataFrame([features]).reindex(columns=self.feature_names)
        missing = int((~np.isfinite(frame.to_numpy(dtype=float))).sum())
        matrix = self.detector.bundle.preprocessor.transform(frame)
        probability = float(positive_probability(self.detector.bundle.estimator, matrix)[0])
        if not np.isfinite(probability):
            raise DeterministicError("estimator returned a non-finite probability")
        probability = min(max(probability, 0.0), 1.0)
        prediction = DeterministicPrediction(
            task=self.task,
            probability=probability,
            label=1 if probability >= 0.5 else 0,
            class_names=self.class_names,
            feature_count=len(self.feature_names),
            missing_feature_count=missing,
            model_name=self.detector.model_name,
        )
        return prediction, bundle

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    def describe(self) -> dict[str, Any]:
        return {
            "family": "deterministic",
            "task": self.task,
            "bundle": self.bundle_path.relative_to(self.bundle_dir.parents[3]).as_posix(),
            "model_name": self.detector.model_name,
            "feature_count": len(self.feature_names),
            "class_names": list(self.class_names),
            "positive_class_index": self.positive_class_index,
            "bundle_sha256": self.manifest.get("bundle_sha256"),
            "split_sha256": self.manifest.get("split_sha256"),
            "verification": self.manifest.get("verification"),
        }


def load_adapters(
    *,
    config_name: str = DEFAULT_CONFIG_NAME,
    verify_hashes: bool = True,
) -> dict[str, DeterministicAdapter]:
    """Load every strict-split deterministic bundle once."""

    adapters: dict[str, DeterministicAdapter] = {}
    for task in ("task1", "task2", "task5", "biscope_ai_only"):
        adapters[task] = DeterministicAdapter(
            task, config_name=config_name, verify_hashes=verify_hashes
        )
    return adapters


__all__ = [
    "DEFAULT_CONFIG_NAME",
    "DeterministicAdapter",
    "DeterministicError",
    "DeterministicPrediction",
    "DeterministicUnavailable",
    "load_adapters",
]
