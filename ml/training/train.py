"""Train, evaluate and save the Cleveland baseline model.

1. Load and validate the Cleveland data.
2. Stratified 80/20 split; the test set is held back until the end.
3. Compare six models with 5-fold CV on the training set.
4. Pick the best by stability-adjusted ROC-AUC and tune it.
5. Evaluate once on the test set, then save the model, metrics and plots.

Run from the project root:
    python -m ml.training.train
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import data_loader as dl
from .. import data_validation as dv
from .. import dataset_config as cfg
from . import artifacts, evaluate, experiment, tune
from .model_registry import get_model_specs
from .split import stratified_split

MODEL_VERSION = "v1"
REPORTS_PLOTS_DIR = cfg.PROJECT_ROOT / "reports" / "figures"


def run(version: str = MODEL_VERSION) -> dict:
    """Execute the full experiment and persist an artifact. Returns a summary."""
    # Load and validate
    df = dl.load_cleveland()
    report = dv.validate_schema(df, source_label="cleveland")
    if not report.is_valid:
        raise RuntimeError(f"Dataset failed validation:\n{report.to_text()}")

    x, y = dl.split_features_target(df)

    # Split
    split = stratified_split(x, y)
    print("Split:", split.summary())

    # Compare models with CV on the training set
    outcome = experiment.compare_models(split.x_train, split.y_train)
    table = experiment.comparison_table(outcome)
    print("\nCV comparison (stability-adjusted AUC ranked):")
    print(table.to_string(index=False))

    # Pick the best model
    selected_key = outcome.selected_key
    specs = get_model_specs()
    selected_spec = specs[selected_key]
    print(f"\nSelected model: {selected_spec.name} ({selected_key})")

    # Tune it on the training set
    tuned = tune.tune_model(selected_spec, split.x_train, split.y_train,
                            scoring="roc_auc")
    print("Best params:", tuned.best_params)
    print("Best CV ROC-AUC (tuned):", round(tuned.best_cv_score, 4))

    final_pipeline = tuned.best_estimator  # GridSearchCV refits on the full training set

    # Evaluate once on the held-out test set
    y_pred = final_pipeline.predict(split.x_test)
    y_prob = None
    if hasattr(final_pipeline, "predict_proba"):
        y_prob = final_pipeline.predict_proba(split.x_test)[:, 1]
    test_metrics = evaluate.compute_metrics(split.y_test, y_pred, y_prob)
    print("\nTest metrics:", json.dumps(test_metrics.to_dict(), indent=2))

    # Plots
    REPORTS_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    evaluate.plot_confusion_matrix(
        split.y_test, y_pred, REPORTS_PLOTS_DIR / "confusion_matrix.png",
        f"{selected_spec.name} — test confusion matrix")
    evaluate.plot_model_comparison(
        {k: outcome.cv_results[k].means for k in outcome.cv_results},
        "roc_auc", REPORTS_PLOTS_DIR / "model_comparison_roc_auc.png")
    if y_prob is not None:
        evaluate.plot_roc_curve(
            split.y_test, y_prob, REPORTS_PLOTS_DIR / "roc_curve.png",
            f"{selected_spec.name} — test ROC")
        evaluate.plot_pr_curve(
            split.y_test, y_prob, REPORTS_PLOTS_DIR / "pr_curve.png",
            f"{selected_spec.name} — test PR")

    # Save the artifact
    cv_results_serializable = {
        k: cv.to_dict() for k, cv in outcome.cv_results.items()
    }
    dataset_info = {
        "source_key": "cleveland",
        "name": "UCI Heart Disease (Cleveland processed subset)",
        "version": "v1",
        "n_records": int(len(df)),
        "n_features": len(cfg.FEATURE_ORDER),
        "missing_values_handled": "median (numeric) / most_frequent (categorical) inside pipeline",
    }
    paths = artifacts.save_artifact(
        version=version,
        fitted_pipeline=final_pipeline,
        model_name=selected_spec.name,
        best_params={k: _jsonify(v) for k, v in tuned.best_params.items()},
        split_summary=split.summary(),
        cv_config={"n_splits": tune.N_SPLITS, "shuffle": True,
                   "random_state": tune.RANDOM_STATE, "scoring": list(tune.CV_SCORING)},
        cv_results=cv_results_serializable,
        test_metrics=test_metrics.to_dict(),
        dataset_info=dataset_info,
        random_seed=42,
    )
    print(f"\nArtifact saved to: {paths.version_dir}")

    return {
        "selected_key": selected_key,
        "selected_name": selected_spec.name,
        "comparison_table": table,
        "test_metrics": test_metrics.to_dict(),
        "best_params": tuned.best_params,
        "artifact_dir": str(paths.version_dir),
        "cv_results": cv_results_serializable,
        "split_summary": split.summary(),
    }


def _jsonify(v):
    if isinstance(v, (int, float, str)) or v is None:
        return v
    return str(v)


if __name__ == "__main__":
    run()
