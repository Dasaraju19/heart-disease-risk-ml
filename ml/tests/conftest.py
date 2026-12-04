"""Shared pytest fixtures: small controlled frames (no real/synthetic clinical data)."""

from __future__ import annotations

import pandas as pd
import pytest

from ml import dataset_config as cfg


def _base_row() -> dict:
    """One schema-valid feature row (values within allowed sets/ranges)."""
    return {
        "patient_id": "t0001",
        "slope_of_peak_exercise_st_segment": 2,
        "thal": "normal",
        "resting_blood_pressure": 130,
        "chest_pain_type": 3,
        "num_major_vessels": 0,
        "fasting_blood_sugar_gt_120_mg_per_dl": 0,
        "resting_ekg_results": 2,
        "serum_cholesterol_mg_per_dl": 240,
        "oldpeak_eq_st_depression": 1.0,
        "sex": 1,
        "age": 54,
        "max_heart_rate_achieved": 150,
        "exercise_induced_angina": 0,
        cfg.TARGET: 1,
    }


@pytest.fixture
def valid_df() -> pd.DataFrame:
    """A tiny valid dataset with unique ids and both target classes."""
    rows = []
    for i in range(6):
        r = _base_row()
        r["patient_id"] = f"t{i:04d}"
        r["age"] = 40 + i
        r["thal"] = ["normal", "fixed_defect", "reversible_defect"][i % 3]
        r[cfg.TARGET] = i % 2
        rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture
def raw_uci_df() -> pd.DataFrame:
    """A tiny raw-UCI-style frame (short names, numeric thal, num 0-4)."""
    return pd.DataFrame([
        {"age": 54, "sex": 1, "cp": 3, "trestbps": 130, "chol": 240,
         "fbs": 0, "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 1.0,
         "slope": 2, "ca": 0, "thal": 3, "num": 0},
        {"age": 60, "sex": 1, "cp": 4, "trestbps": 140, "chol": 290,
         "fbs": 1, "restecg": 0, "thalach": 120, "exang": 1, "oldpeak": 2.5,
         "slope": 3, "ca": 2, "thal": 7, "num": 3},
        {"age": 45, "sex": 0, "cp": 2, "trestbps": 120, "chol": 210,
         "fbs": 0, "restecg": 0, "thalach": 170, "exang": 0, "oldpeak": 0.0,
         "slope": 1, "ca": 0, "thal": 6, "num": 1},
    ])
