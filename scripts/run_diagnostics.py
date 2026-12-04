"""Nested CV and calibration checks for the Cleveland baseline.

Uses the same split as ``ml.training.train`` and only its training part, so
the test set stays untouched.

Run:
    python scripts/run_diagnostics.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace

from pathlib import Path

from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import data_loader as dl  # noqa: E402
from ml import dataset_config as cfg  # noqa: E402
from ml.training import calibration, nested_cv  # noqa: E402
from ml.training.model_registry import (  # noqa: E402
    RANDOM_STATE, build_pipeline, get_model_specs,
)
from ml.training.split import stratified_split  # noqa: E402

PLOTS_DIR = cfg.PROJECT_ROOT / "reports" / "figures"


def _nested_specs():
    """Registry specs with a plain SVC instead of the calibrated wrapper.

    ROC-AUC only needs a score, and the calibrated SVC is very slow under
    nested grid search.
    """
    specs = get_model_specs()
    svm = specs["svm"]
    plain_svm = replace(
        svm,
        estimator=SVC(kernel="rbf", random_state=RANDOM_STATE),
        param_grid={
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__gamma": ["scale", "auto"],
            "classifier__class_weight": [None, "balanced"],
        },
    )
    specs["svm"] = plain_svm
    return specs


def main() -> None:
    df = dl.load_cleveland()
    x, y = dl.split_features_target(df)
    split = stratified_split(x, y)

    # Nested CV on the training set only
    print("=== NESTED CV (roc_auc) on training partition ===")
    nested = nested_cv.nested_cv_all(
        split.x_train, split.y_train, specs=_nested_specs(), scoring="roc_auc")
    nested_summary = {k: r.to_dict() for k, r in nested.items()}
    ranked = sorted(nested.items(), key=lambda kv: kv[1].mean, reverse=True)
    for k, r in ranked:
        print(f"  {r.name:<22} nested AUC = {r.mean:.4f} +/- {r.std:.4f}")

    # Calibration of the selected model (Logistic Regression)
    # Best parameters found by ml.training.train.
    specs = get_model_specs()
    lr_spec = specs["logistic_regression"]
    lr_pipeline = build_pipeline(lr_spec)
    lr_pipeline.set_params(
        classifier__C=0.1, classifier__class_weight="balanced"
    )

    print("\n=== CALIBRATION (training partition, CV out-of-fold) ===")
    calib = calibration.compare_calibration(lr_pipeline, split.x_train, split.y_train)
    for label, m in calib.items():
        print(f"  {label:<13} Brier={m.brier:.4f}  log_loss={m.log_loss:.4f}")

    calibration.plot_calibration_curves(
        calib, PLOTS_DIR / "calibration_curves.png",
        "Logistic Regression — calibration (train CV)")

    # machine-readable dump
    out = {
        "nested_cv": nested_summary,
        "calibration": {k: m.to_dict() for k, m in calib.items()},
    }
    (cfg.PROJECT_ROOT / "reports" / "cleveland_diagnostics.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("\nSaved reports/cleveland_diagnostics.json and calibration_curves.png")


if __name__ == "__main__":
    main()
