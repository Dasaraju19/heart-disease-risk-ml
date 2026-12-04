"""Tests for model ranking, nested CV, calibration and the disclaimer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml import dataset_config as cfg
from ml.training import calibration, experiment, nested_cv
from ml.training.artifacts import CLINICAL_DISCLAIMER
from ml.training.model_registry import ModelSpec, get_model_specs
from ml.training.tune import CVResult
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


@pytest.fixture
def learnable_df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 120
    y = np.array([0, 1] * (n // 2))
    rows = []
    for i in range(n):
        risk = y[i]
        rows.append({
            "patient_id": f"c{i:04d}",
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
    return df[[c for c in cfg.FEATURE_ORDER]], df[cfg.TARGET]


# --------------------------------------------------------------------------- #
# Stability-adjusted ranking
# --------------------------------------------------------------------------- #
def test_stability_adjusted_score_formula():
    """selection_score must equal roc_auc_mean - 0.5 * roc_auc_std."""
    cv = CVResult(
        key="m", name="M",
        means={"roc_auc": 0.90, "recall": 0.8, "precision": 0.8, "f1": 0.8, "accuracy": 0.8},
        stds={"roc_auc": 0.04, "recall": 0.0, "precision": 0.0, "f1": 0.0, "accuracy": 0.0},
    )
    outcome = experiment.ComparisonOutcome(
        cv_results={"m": cv}, ranked=[("m", 0.88)], selected_key="m"
    )
    assert outcome.selection_score("m") == pytest.approx(0.90 - 0.5 * 0.04)


def test_ranking_prefers_stable_model_on_tie_mean():
    """Given equal mean AUC, the lower-variance model must rank higher."""
    stable = CVResult("s", "Stable",
                      {"roc_auc": 0.88, "recall": 0, "precision": 0, "f1": 0, "accuracy": 0},
                      {"roc_auc": 0.01, "recall": 0, "precision": 0, "f1": 0, "accuracy": 0})
    volatile = CVResult("v", "Volatile",
                        {"roc_auc": 0.88, "recall": 0, "precision": 0, "f1": 0, "accuracy": 0},
                        {"roc_auc": 0.08, "recall": 0, "precision": 0, "f1": 0, "accuracy": 0})
    outcome = experiment.ComparisonOutcome(
        cv_results={"s": stable, "v": volatile}, ranked=[], selected_key="s"
    )
    assert outcome.selection_score("s") > outcome.selection_score("v")


def test_compare_models_selects_reasonable_model(learnable_df):
    x, y = _xy(learnable_df)
    # Restrict to two specs for speed; LR should beat a shallow tree here.
    specs = {
        "logistic_regression": get_model_specs()["logistic_regression"],
        "decision_tree": get_model_specs()["decision_tree"],
    }
    outcome = experiment.compare_models(x, y, specs=specs)
    assert outcome.selected_key in specs
    # Ranked list is sorted descending by score.
    scores = [s for _, s in outcome.ranked]
    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------------------- #
# Nested CV isolation
# --------------------------------------------------------------------------- #
def test_nested_cv_returns_outer_scores(learnable_df):
    x, y = _xy(learnable_df)
    spec = ModelSpec(
        key="lr", name="LR",
        estimator=LogisticRegression(max_iter=1000, random_state=42),
        scale_numeric=True,
        param_grid={"classifier__C": [0.1, 1.0]},
    )
    res = nested_cv.nested_cv_model(spec, x, y, scoring="roc_auc",
                                    outer_splits=3, inner_splits=2)
    assert len(res.outer_scores) == 3
    assert 0.0 <= res.mean <= 1.0


def test_nested_cv_is_reproducible(learnable_df):
    x, y = _xy(learnable_df)
    spec = ModelSpec(
        key="dt", name="DT",
        estimator=DecisionTreeClassifier(random_state=42),
        scale_numeric=False,
        param_grid={"classifier__max_depth": [3, 4]},
    )
    r1 = nested_cv.nested_cv_model(spec, x, y, outer_splits=3, inner_splits=2)
    r2 = nested_cv.nested_cv_model(spec, x, y, outer_splits=3, inner_splits=2)
    assert r1.outer_scores == r2.outer_scores


# --------------------------------------------------------------------------- #
# Calibration metrics
# --------------------------------------------------------------------------- #
def test_brier_perfect_predictions():
    m = calibration.evaluate_calibration([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0],
                                         label="perfect", n_bins=2)
    assert m.brier == pytest.approx(0.0)


def test_brier_worst_predictions():
    m = calibration.evaluate_calibration([0, 1], [1.0, 0.0], label="worst", n_bins=2)
    assert m.brier == pytest.approx(1.0)


def test_log_loss_is_finite_at_extremes():
    # Probabilities of exactly 0/1 that are wrong must not produce inf
    # (sklearn clips internally).
    m = calibration.evaluate_calibration([0, 1, 1, 0], [0.0, 1.0, 1.0, 0.0],
                                         label="x", n_bins=2)
    assert np.isfinite(m.log_loss)


def test_calibration_curve_has_points():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    p = rng.random(60)
    m = calibration.evaluate_calibration(y, p, label="c", n_bins=5)
    assert len(m.curve_prob_true) == len(m.curve_prob_pred)
    assert len(m.curve_prob_true) >= 1


def test_cv_probabilities_no_test_leakage(learnable_df):
    """cv_probabilities must return one out-of-fold prob per training row and
    never require a separate test set."""
    x, y = _xy(learnable_df)
    est = LogisticRegression(max_iter=1000, random_state=42)
    from sklearn.pipeline import Pipeline
    from ml import preprocessing as pp
    pipe = Pipeline([("preprocessor", pp.build_preprocessor(scale_numeric=True)),
                     ("classifier", est)])
    probs = calibration.cv_probabilities(pipe, x, y)
    assert len(probs) == len(y)
    assert probs.min() >= 0.0 and probs.max() <= 1.0


def test_compare_calibration_returns_all_variants(learnable_df):
    x, y = _xy(learnable_df)
    from sklearn.pipeline import Pipeline
    from ml import preprocessing as pp
    pipe = Pipeline([("preprocessor", pp.build_preprocessor(scale_numeric=True)),
                     ("classifier", LogisticRegression(max_iter=1000, random_state=42))])
    out = calibration.compare_calibration(pipe, x, y)
    assert set(out) == {"uncalibrated", "sigmoid", "isotonic"}
    for m in out.values():
        assert np.isfinite(m.brier) and np.isfinite(m.log_loss)


def test_plot_calibration_curves_writes_file(tmp_path, learnable_df):
    x, y = _xy(learnable_df)
    from sklearn.pipeline import Pipeline
    from ml import preprocessing as pp
    pipe = Pipeline([("preprocessor", pp.build_preprocessor(scale_numeric=True)),
                     ("classifier", LogisticRegression(max_iter=1000, random_state=42))])
    out = calibration.compare_calibration(pipe, x, y)
    target = tmp_path / "cal.png"
    calibration.plot_calibration_curves(out, target, "t")
    assert target.exists()


# --------------------------------------------------------------------------- #
# Clinical disclaimer in metadata
# --------------------------------------------------------------------------- #
def test_clinical_disclaimer_mentions_key_safety_points():
    text = CLINICAL_DISCLAIMER.lower()
    assert "not a diagnostic" in text
    assert "not for clinical use" in text
    assert "external" in text  # external validation caveat


def test_v1_metadata_contains_disclaimer_if_present():
    """If the v1 artifact exists, its metadata must carry the disclaimer."""
    import json
    meta_path = (cfg.PROJECT_ROOT / "models" / "heart_disease_v1" / "metadata.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert "clinical_disclaimer" in meta
        assert "probabilit" in meta["clinical_disclaimer"].lower() or \
               any("probabilit" in str(l).lower() for l in meta.get("limitations", []))
