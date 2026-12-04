"""Tests for the ml.training package (split, registry, metrics, artifacts)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml import dataset_config as cfg
from ml.training import artifacts, evaluate, experiment, tune
from ml.training.model_registry import build_pipeline, get_model_specs
from ml.training.split import stratified_split


# --------------------------------------------------------------------------- #
# Fixtures: a small but learnable 2-class dataset in our schema
# --------------------------------------------------------------------------- #
@pytest.fixture
def learnable_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 80
    y = np.array([0, 1] * (n // 2))
    rows = []
    for i in range(n):
        risk = y[i]
        rows.append({
            "patient_id": f"x{i:04d}",
            "slope_of_peak_exercise_st_segment": int(rng.choice([1, 2, 3])),
            "thal": "reversible_defect" if risk else "normal",
            "resting_blood_pressure": int(120 + risk * 15 + rng.integers(-8, 8)),
            "chest_pain_type": int(rng.choice([1, 2, 3, 4])),
            "num_major_vessels": int(min(3, risk + rng.integers(0, 2))),
            "fasting_blood_sugar_gt_120_mg_per_dl": int(rng.integers(0, 2)),
            "resting_ekg_results": int(rng.choice([0, 1, 2])),
            "serum_cholesterol_mg_per_dl": int(230 + risk * 20 + rng.integers(-20, 20)),
            "oldpeak_eq_st_depression": round(float(risk * 1.5 + rng.random()), 1),
            "sex": int(rng.integers(0, 2)),
            "age": int(50 + risk * 6 + rng.integers(-5, 5)),
            "max_heart_rate_achieved": int(160 - risk * 15 + rng.integers(-10, 10)),
            "exercise_induced_angina": int(risk if rng.random() > 0.3 else 1 - risk),
            cfg.TARGET: int(risk),
        })
    return pd.DataFrame(rows)


def _xy(df):
    x = df[[c for c in cfg.FEATURE_ORDER]]
    y = df[cfg.TARGET]
    return x, y


# --------------------------------------------------------------------------- #
# Split / stratification
# --------------------------------------------------------------------------- #
def test_split_is_reproducible(learnable_df):
    x, y = _xy(learnable_df)
    s1 = stratified_split(x, y)
    s2 = stratified_split(x, y)
    assert list(s1.x_test.index) == list(s2.x_test.index)


def test_split_sizes_and_stratification(learnable_df):
    x, y = _xy(learnable_df)
    s = stratified_split(x, y)
    assert len(s.y_test) == round(0.20 * len(y))
    # Class proportions preserved within a small tolerance.
    train_pos = s.y_train.mean()
    full_pos = y.mean()
    assert abs(train_pos - full_pos) < 0.1


def test_split_requires_two_classes():
    x = pd.DataFrame({c: [1, 2, 3] for c in cfg.FEATURE_ORDER})
    y = pd.Series([1, 1, 1], name=cfg.TARGET)
    with pytest.raises(ValueError):
        stratified_split(x, y)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_registry_has_six_models():
    specs = get_model_specs()
    assert len(specs) == 6
    assert set(specs) == {
        "logistic_regression", "random_forest", "svm",
        "knn", "decision_tree", "gradient_boosting",
    }


def test_scale_sensitive_models_scale_and_trees_do_not():
    specs = get_model_specs()
    assert specs["logistic_regression"].scale_numeric is True
    assert specs["svm"].scale_numeric is True
    assert specs["knn"].scale_numeric is True
    assert specs["random_forest"].scale_numeric is False
    assert specs["decision_tree"].scale_numeric is False
    assert specs["gradient_boosting"].scale_numeric is False


def test_build_pipeline_fits_and_predicts(learnable_df):
    x, y = _xy(learnable_df)
    pipe = build_pipeline(get_model_specs()["logistic_regression"])
    pipe.fit(x, y)
    preds = pipe.predict(x)
    assert set(np.unique(preds)) <= {0, 1}


# --------------------------------------------------------------------------- #
# Metrics / specificity
# --------------------------------------------------------------------------- #
def test_specificity_perfect_negatives():
    # All actual negatives predicted negative -> specificity 1.0
    y_true = [0, 0, 0, 1]
    y_pred = [0, 0, 0, 1]
    assert evaluate.specificity_score(y_true, y_pred) == 1.0


def test_specificity_no_negatives_is_zero():
    # No actual negatives -> TN+FP = 0 -> safe 0.0 (no ZeroDivisionError)
    y_true = [1, 1, 1]
    y_pred = [1, 0, 1]
    assert evaluate.specificity_score(y_true, y_pred) == 0.0


def test_compute_metrics_known_confusion():
    # Construct: tn=2, fp=1, fn=1, tp=2
    y_true = [0, 0, 0, 1, 1, 1]
    y_pred = [0, 0, 1, 0, 1, 1]
    m = evaluate.compute_metrics(y_true, y_pred)
    assert (m.tn, m.fp, m.fn, m.tp) == (2, 1, 1, 2)
    assert m.specificity == pytest.approx(2 / 3)
    assert m.recall == pytest.approx(2 / 3)
    # No probabilities -> AUCs are None.
    assert m.roc_auc is None and m.pr_auc is None


def test_compute_metrics_with_probabilities():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.8, 0.9]
    m = evaluate.compute_metrics(y_true, y_pred, y_prob)
    assert m.roc_auc == pytest.approx(1.0)
    assert m.pr_auc is not None


# --------------------------------------------------------------------------- #
# Artifacts / metadata
# --------------------------------------------------------------------------- #
def test_save_and_load_artifact_roundtrip(tmp_path, monkeypatch, learnable_df):
    # Redirect MODELS_DIR to a temp location so we never touch real artifacts.
    monkeypatch.setattr(artifacts, "MODELS_DIR", tmp_path / "models")
    x, y = _xy(learnable_df)
    pipe = build_pipeline(get_model_specs()["logistic_regression"])
    pipe.fit(x, y)

    paths = artifacts.save_artifact(
        version="vtest",
        fitted_pipeline=pipe,
        model_name="Logistic Regression",
        best_params={"classifier__C": 1.0},
        split_summary={"n_train": 64, "n_test": 16},
        cv_config={"n_splits": 5},
        cv_results={"logistic_regression": {"accuracy": 0.8}},
        test_metrics={"accuracy": 0.81, "specificity": 0.75},
        dataset_info={"name": "test", "n_records": 80},
    )
    assert paths.model_path.exists()
    assert paths.metadata_path.exists()
    assert paths.metrics_path.exists()
    assert paths.schema_path.exists()

    loaded, metadata = artifacts.load_artifact("vtest")
    preds = loaded.predict(x)
    assert len(preds) == len(x)
    # Metadata completeness.
    for key in ("model_name", "model_version", "training_timestamp_utc",
                "dataset", "feature_order", "hyperparameters",
                "dependency_versions", "random_seed", "clinical_disclaimer"):
        assert key in metadata, key
    assert metadata["feature_order"] == list(cfg.FEATURE_ORDER)


def test_save_artifact_refuses_overwrite(tmp_path, monkeypatch, learnable_df):
    monkeypatch.setattr(artifacts, "MODELS_DIR", tmp_path / "models")
    x, y = _xy(learnable_df)
    pipe = build_pipeline(get_model_specs()["logistic_regression"]).fit(x, y)
    kwargs = dict(
        fitted_pipeline=pipe, model_name="LR", best_params={},
        split_summary={}, cv_config={}, cv_results={},
        test_metrics={}, dataset_info={},
    )
    artifacts.save_artifact(version="vdup", **kwargs)
    with pytest.raises(FileExistsError):
        artifacts.save_artifact(version="vdup", **kwargs)


def test_feature_schema_is_complete_and_serializable():
    schema = artifacts.build_feature_schema()
    assert schema["feature_order"] == list(cfg.FEATURE_ORDER)
    assert schema["target"] == cfg.TARGET
    # Must be JSON-serializable.
    json.dumps(schema)


# --------------------------------------------------------------------------- #
# Leakage prevention (CV uses pipelines; preprocessing not pre-fit on full data)
# --------------------------------------------------------------------------- #
def test_cross_validate_runs_through_pipeline(learnable_df):
    x, y = _xy(learnable_df)
    spec = get_model_specs()["logistic_regression"]
    cv = tune.cross_validate_model(spec, x, y)
    assert "roc_auc" in cv.means and "recall" in cv.means
    assert 0.0 <= cv.means["roc_auc"] <= 1.0
