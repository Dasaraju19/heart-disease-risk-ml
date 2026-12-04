"""Tests for the multi-site model helpers and SHAP explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import data_loader as dl
from ml import dataset_config as cfg
from ml import multisite as ms
from ml.explain import PipelineExplainer, source_feature

SITES = ["cleveland", "hungary", "va_long_beach"]


@pytest.fixture(scope="module")
def sites_df() -> pd.DataFrame:
    """Small learnable dataset spread over three sites."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(240):
        sick = i % 2
        rows.append({
            cfg.PATIENT_ID: f"p{i:04d}",
            "slope_of_peak_exercise_st_segment": int(rng.choice([1, 2, 3])),
            "thal": "normal",
            "resting_blood_pressure": float(125 + 10 * sick + rng.integers(-10, 10)),
            "chest_pain_type": 4 if sick and rng.random() < 0.8 else int(rng.choice([1, 2, 3])),
            "num_major_vessels": 0,
            "fasting_blood_sugar_gt_120_mg_per_dl": int(rng.integers(0, 2)),
            "resting_ekg_results": int(rng.choice([0, 1, 2])),
            "serum_cholesterol_mg_per_dl": np.nan if i % 17 == 0 else float(230 + rng.integers(-30, 30)),
            "oldpeak_eq_st_depression": round(float(sick * 1.5 + rng.random()), 1),
            "sex": int(rng.integers(0, 2)),
            "age": int(50 + 5 * sick + rng.integers(-8, 8)),
            "max_heart_rate_achieved": float(150 - 20 * sick + rng.integers(-10, 10)),
            "exercise_induced_angina": sick if rng.random() < 0.8 else 1 - sick,
            cfg.TARGET: sick,
            cfg.SITE: SITES[i % 3],
        })
    return pd.DataFrame(rows)


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    prob = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    t = ms.threshold_for_sensitivity(y, prob, 0.9)
    sens, _ = ms.sens_spec(y, (prob >= t).astype(int))
    assert sens >= 0.9
    # The next-higher positive score would fall below target.
    pos = prob[y == 1]
    higher = pos[pos > t]
    if len(higher):
        sens_up, _ = ms.sens_spec(y, (prob >= higher.min()).astype(int))
        assert sens_up < 0.9


def test_sens_spec():
    sens, spec = ms.sens_spec([1, 1, 0, 0], [1, 0, 0, 1])
    assert sens == 0.5 and spec == 0.5


def test_ece_zero_when_predictions_match_rates():
    y = np.array([0, 1] * 50)
    assert ms.expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)


def test_recalibrate_intercept_matches_local_rate():
    rng = np.random.default_rng(1)
    prob = rng.uniform(0.2, 0.6, 200)          # model says ~40%
    y = (rng.random(200) < 0.85).astype(int)   # site really has ~85%
    new = ms.recalibrate_intercept(y, prob, prob)
    assert new.mean() == pytest.approx(y.mean(), abs=1e-6)
    # Monotonic: patient ranking is unchanged.
    assert (np.argsort(new) == np.argsort(prob)).all()


def test_loso_oof_never_trains_on_the_scored_site(sites_df):
    seen = []

    class Spy:
        def fit(self, x, y):
            seen.append(len(x))
            return self

        def predict_proba(self, x):
            return np.tile([0.5, 0.5], (len(x), 1))

    oof = ms.loso_oof(lambda: Spy(), sites_df)
    assert oof.notna().all()
    assert sorted(seen) == [160, 160, 160]  # each fit sees the other two sites


def test_missing_indicators_off_by_default(sites_df):
    x, y = dl.split_features_target(sites_df)
    names = ms.make_pipeline("logreg").fit(x, y).named_steps["preprocessor"].get_feature_names_out()
    assert not any("missingindicator" in n for n in names)
    names_on = ms.make_pipeline("logreg", missing_indicators=True).fit(x, y) \
        .named_steps["preprocessor"].get_feature_names_out()
    assert any("missingindicator" in n for n in names_on)


def test_tune_returns_params(sites_df):
    out = ms.tune("logreg", sites_df, n_trials=2)
    assert set(out["params"]) == {"C", "class_weight"}
    assert 0.5 < out["score"] <= 1.0


def test_age_groups():
    groups = ms.age_group(pd.Series([30, 45, 54, 55, 64, 65, 80]))
    assert list(groups.astype(str)) == ["<45", "45-54", "45-54", "55-64", "55-64", "65+", "65+"]


@pytest.mark.parametrize("column,expected", [
    ("num__age", "age"),
    ("num__missingindicator_serum_cholesterol_mg_per_dl", "serum_cholesterol_mg_per_dl"),
    ("cat__chest_pain_type_4.0", "chest_pain_type"),
    ("cat__exercise_induced_angina_1.0", "exercise_induced_angina"),
])
def test_source_feature(column, expected):
    assert source_feature(column, list(cfg.FEATURE_ORDER)) == expected


@pytest.mark.parametrize("model", ["logreg", "lightgbm"])
def test_explanations_add_up_to_model_output(sites_df, model):
    x, y = dl.split_features_target(sites_df)
    params = {"n_estimators": 30} if model == "lightgbm" else {}
    pipe = ms.make_pipeline(model, params).fit(x, y)
    explainer = PipelineExplainer(pipe, x.head(60))
    contrib = explainer.contributions(x.head(20))
    assert list(contrib.columns) == explainer.features
    assert len(explainer.features) == 10
    prob = pipe.predict_proba(x.head(20))[:, 1]
    log_odds = np.log(prob / (1 - prob))
    assert np.allclose(explainer.base_value + contrib.sum(axis=1), log_odds, atol=1e-5)


def test_explain_one_is_json_friendly(sites_df):
    import json
    x, y = dl.split_features_target(sites_df)
    pipe = ms.make_pipeline("logreg").fit(x, y)
    out = PipelineExplainer(pipe, x.head(60)).explain_one(x.iloc[[0]], top=3)
    assert len(out) == 3
    json.dumps(out)
    assert {o["direction"] for o in out} <= {"raises risk", "lowers risk"}
