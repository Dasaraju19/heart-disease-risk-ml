"""Saving and loading versioned model artifacts.

Each version lives in ``models/heart_disease_<version>/`` with the fitted
pipeline, metadata, metrics and input schema. ``models/current_model.json``
points at the active version.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .. import dataset_config as cfg

PROJECT_ROOT = cfg.PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"

CLINICAL_DISCLAIMER = (
    "Research prototype for heart disease risk estimation. Not a diagnostic "
    "device and not for clinical use. Predicted probabilities are model "
    "outputs, not calibrated clinical risk. Trained on historical UCI data "
    "(collected around 1988) without external clinical validation or "
    "regulatory review."
)


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "sklearn", "joblib"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception:  # pragma: no cover - defensive
            versions[mod] = "not_installed"
    return versions


@dataclass
class ArtifactPaths:
    """Resolved paths for a saved model version."""

    version_dir: Path
    model_path: Path
    metadata_path: Path
    metrics_path: Path
    schema_path: Path


def resolve_paths(version: str) -> ArtifactPaths:
    vdir = MODELS_DIR / f"heart_disease_{version}"
    return ArtifactPaths(
        version_dir=vdir,
        model_path=vdir / "model.joblib",
        metadata_path=vdir / "metadata.json",
        metrics_path=vdir / "metrics.json",
        schema_path=vdir / "feature_schema.json",
    )


def build_feature_schema() -> dict[str, object]:
    """Serializable description of expected model input."""
    return {
        "feature_order": list(cfg.FEATURE_ORDER),
        "numeric_features": list(cfg.NUMERIC_FEATURES),
        "categorical_features": list(cfg.CATEGORICAL_FEATURES),
        "allowed_categorical": {
            k: sorted(map(_jsonify, v))
            for k, v in cfg.ALLOWED_CATEGORICAL.items()
        },
        "numeric_ranges": {k: list(v) for k, v in cfg.NUMERIC_RANGES.items()},
        "target": cfg.TARGET,
        "target_values": sorted(cfg.ALLOWED_TARGET),
    }


def _jsonify(v):
    """Make numpy/str/int values JSON-friendly and sortable."""
    if isinstance(v, (int, float, str)):
        return v
    return str(v)


def save_artifact(
    *,
    version: str,
    fitted_pipeline,
    model_name: str,
    best_params: dict,
    split_summary: dict,
    cv_config: dict,
    cv_results: dict,
    test_metrics: dict,
    dataset_info: dict,
    random_seed: int = 42,
    set_current: bool = True,
) -> ArtifactPaths:
    """Persist the fitted pipeline + metadata/metrics/schema JSON.

    Refuses to overwrite an existing version directory to protect prior runs.
    """
    paths = resolve_paths(version)
    if paths.version_dir.exists():
        raise FileExistsError(
            f"Version dir already exists: {paths.version_dir}. "
            "Bump the version instead of overwriting."
        )
    paths.version_dir.mkdir(parents=True, exist_ok=False)

    # 1) the fitted pipeline (preprocessing + model together)
    joblib.dump(fitted_pipeline, paths.model_path)

    # 2) metadata
    metadata = {
        "model_name": model_name,
        "model_version": version,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_info,
        "feature_order": list(cfg.FEATURE_ORDER),
        "target_definition": f"{cfg.TARGET} in {sorted(cfg.ALLOWED_TARGET)} (UCI num>0)",
        "preprocessing": {
            "numeric_imputer": "median",
            "categorical_imputer": "most_frequent",
            "scaling": "StandardScaler for scale-sensitive models only",
            "encoding": "OneHotEncoder(handle_unknown='ignore')",
        },
        "split_config": split_summary,
        "cross_validation": cv_config,
        "hyperparameters": best_params,
        "dependency_versions": _dependency_versions(),
        "random_seed": random_seed,
        "clinical_disclaimer": CLINICAL_DISCLAIMER,
        "limitations": [
            "Small dataset (303 records).",
            "Historically dated (c.1988), four-site cohort; potential bias.",
            "No independent external clinical validation.",
            "Six missing values imputed inside the pipeline (median/mode).",
        ],
    }
    paths.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 3) metrics (CV + final test, clearly separated)
    metrics = {
        "cross_validation": cv_results,
        "final_test": test_metrics,
        "note": "CV metrics drove model selection; final_test was evaluated once.",
    }
    paths.metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 4) feature schema
    paths.schema_path.write_text(
        json.dumps(build_feature_schema(), indent=2), encoding="utf-8"
    )

    if set_current:
        # Record a project-relative path when possible, else absolute. This
        # stays robust if MODELS_DIR is relocated (e.g. tests, deployments).
        try:
            model_dir = str(paths.version_dir.relative_to(PROJECT_ROOT))
        except ValueError:
            model_dir = str(paths.version_dir)
        pointer = {
            "current_version": version,
            "model_dir": model_dir,
            "model_name": model_name,
        }
        (MODELS_DIR / "current_model.json").write_text(
            json.dumps(pointer, indent=2), encoding="utf-8"
        )

    return paths


def load_artifact(version: str):
    """Load a saved pipeline and its metadata."""
    paths = resolve_paths(version)
    if not paths.model_path.exists():
        raise FileNotFoundError(f"No model artifact at {paths.model_path}")
    pipeline = joblib.load(paths.model_path)
    metadata = json.loads(paths.metadata_path.read_text(encoding="utf-8"))
    return pipeline, metadata
