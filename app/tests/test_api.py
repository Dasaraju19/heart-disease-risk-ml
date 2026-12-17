"""API and Predictor tests against a small model trained on made-up data.

They do not need models/heart_disease_v2, so they run in CI from a clean checkout.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.predictor import InvalidPatient, Predictor
from ml import dataset_config as cfg
from ml import multisite as ms

THRESHOLDS = {"cleveland": 0.30, "hungary": 0.32, "switzerland": 0.28, "va_long_beach": 0.38}

HIGH = {
    "age": 63, "sex": 1, "chest_pain_type": 4, "resting_blood_pressure": 150,
    "serum_cholesterol_mg_per_dl": 280, "fasting_blood_sugar_gt_120_mg_per_dl": 1,
    "resting_ekg_results": 2, "max_heart_rate_achieved": 110,
    "exercise_induced_angina": 1, "oldpeak_eq_st_depression": 3.0,
}
LOW = {
    "age": 41, "sex": 0, "chest_pain_type": 2, "resting_blood_pressure": 120,
    "serum_cholesterol_mg_per_dl": 200, "fasting_blood_sugar_gt_120_mg_per_dl": 0,
    "resting_ekg_results": 0, "max_heart_rate_achieved": 172,
    "exercise_induced_angina": 0, "oldpeak_eq_st_depression": 0.0,
}


def _training_frame(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n):
        sick = i % 2
        rows.append({
            "slope_of_peak_exercise_st_segment": np.nan, "thal": np.nan, "num_major_vessels": np.nan,
            "resting_blood_pressure": float(125 + 10 * sick + rng.integers(-10, 10)),
            "chest_pain_type": 4 if sick and rng.random() < 0.8 else int(rng.choice([1, 2, 3])),
            "fasting_blood_sugar_gt_120_mg_per_dl": int(rng.integers(0, 2)),
            "resting_ekg_results": int(rng.choice([0, 1, 2])),
            "serum_cholesterol_mg_per_dl": np.nan if i % 11 == 0 else float(230 + rng.integers(-30, 30)),
            "oldpeak_eq_st_depression": round(float(sick * 1.5 + rng.random()), 1),
            "sex": int(rng.integers(0, 2)),
            "age": float(50 + 6 * sick + rng.integers(-8, 8)),
            "max_heart_rate_achieved": float(155 - 25 * sick + rng.integers(-10, 10)),
            "exercise_induced_angina": sick if rng.random() < 0.8 else 1 - sick,
            cfg.TARGET: sick,
        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    df = _training_frame()
    x, y = df[list(cfg.FEATURE_ORDER)], df[cfg.TARGET]
    pipeline = ms.make_pipeline("logreg", {"C": 0.5}).fit(x, y)
    out = tmp_path_factory.mktemp("model")
    joblib.dump(pipeline, out / "model.joblib")
    x.sample(50, random_state=0).to_csv(out / "shap_background.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "model_name": "Logistic Regression", "model_version": "test",
        "trained_utc": "2026-01-01T00:00:00+00:00", "hyperparameters": {"C": 0.5},
        "dataset": {"n_patients": len(df)},
        "thresholds": {"target_sensitivity": 0.9, "default": 0.33, "by_site": THRESHOLDS},
        "held_out_site_performance": {}, "limitations": ["test model"],
        "clinical_disclaimer": "test",
    }), encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def predictor(model_dir) -> Predictor:
    return Predictor(model_dir)


@pytest.fixture(scope="module")
def client(predictor):
    with TestClient(create_app(predictor)) as c:
        yield c


# --- Predictor ---------------------------------------------------------------

def test_high_and_low_patients_are_separated(predictor):
    high = predictor.predict(HIGH)
    low = predictor.predict(LOW)
    assert high.probability > 0.7 and high.decision == "refer" and high.risk_band == "high"
    assert low.probability < 0.33 and low.decision == "below_threshold" and low.risk_band == "low"


def test_explanation_adds_up_to_model_log_odds(predictor):
    pred = predictor.predict(HIGH)
    total = pred.base_log_odds + sum(c["contribution"] for c in pred.explanation)
    expected = predictor.pipeline.decision_function(predictor._frame(HIGH))[0]
    assert total == pytest.approx(expected, abs=0.01)
    assert len(pred.explanation) == 10
    assert {c["feature"] for c in pred.explanation} == set(predictor.features)


def test_blank_fields_are_imputed_and_reported(predictor):
    patient = {k: HIGH[k] for k in ("age", "sex", "chest_pain_type")}
    pred = predictor.predict(patient)
    assert set(pred.imputed) == set(predictor.features) - set(patient)
    assert pred.imputed["serum_cholesterol_mg_per_dl"] == predictor.fill_values["serum_cholesterol_mg_per_dl"]
    assert any("not recorded" in w for w in pred.warnings)


def test_site_picks_its_threshold(predictor):
    assert predictor.predict(LOW, site="va_long_beach").threshold == THRESHOLDS["va_long_beach"]
    new = predictor.predict(LOW, site="new")
    assert new.threshold == 0.33
    assert any("New hospital" in w for w in new.warnings)
    known = predictor.predict(HIGH, site="cleveland")
    assert not any("New hospital" in w for w in known.warnings)


@pytest.mark.parametrize("patient, message", [
    ({**LOW, "age": 12}, "age"),
    ({**LOW, "chest_pain_type": 7}, "chest_pain_type"),
    ({"sex": 1, "chest_pain_type": 4}, "'age' is required"),
    ({**LOW, "thal": "normal"}, "Unknown fields"),
    ({**LOW, "serum_cholesterol_mg_per_dl": "high"}, "must be a number"),
])
def test_invalid_patients_are_rejected(predictor, patient, message):
    with pytest.raises(InvalidPatient) as err:
        predictor.predict(patient)
    assert any(message in e for e in err.value.errors)


def test_unknown_site_is_rejected(predictor):
    with pytest.raises(InvalidPatient):
        predictor.predict(LOW, site="mars")


# --- API ---------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "model_version": "test"}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["thresholds"]["by_site"] == THRESHOLDS
    assert info["required_features"] == ["age", "sex", "chest_pain_type"]
    assert len(info["features"]) == 10


def test_predict(client):
    r = client.post("/predict", json={"site": "hungary", "patient": HIGH})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "refer"
    assert body["threshold"] == THRESHOLDS["hungary"]
    assert body["explanation"][0]["label"]


def test_predict_with_nulls(client):
    patient = {**LOW, "serum_cholesterol_mg_per_dl": None, "resting_ekg_results": None}
    body = client.post("/predict", json={"patient": patient}).json()
    assert set(body["imputed"]) == {"serum_cholesterol_mg_per_dl", "resting_ekg_results"}
    assert body["site"] == "new"


@pytest.mark.parametrize("payload", [
    {"patient": {**LOW, "serum_cholesterol_mg_per_dl": 900}},
    {"patient": {**LOW, "sex": 2}},
    {"patient": {k: v for k, v in LOW.items() if k != "age"}},
    {"patient": {**LOW, "thal": "normal"}},
    {"site": "mars", "patient": LOW},
])
def test_predict_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422
