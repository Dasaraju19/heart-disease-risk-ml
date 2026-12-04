"""Tests for data_validation: schema, quality, overlap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml import data_validation as dv
from ml import dataset_config as cfg


def test_valid_frame_passes(valid_df):
    report = dv.validate_schema(valid_df, source_label="valid")
    assert report.is_valid, report.to_text()
    assert report.info["missing_values_total"] == 0


def test_missing_column_is_error(valid_df):
    frame = valid_df.drop(columns=["thal"])
    report = dv.validate_schema(frame)
    assert not report.is_valid
    assert any("thal" in e for e in report.errors)


def test_invalid_category_is_error(valid_df):
    frame = valid_df.copy()
    frame.loc[0, "chest_pain_type"] = 9  # not in {1,2,3,4}
    report = dv.validate_schema(frame)
    assert not report.is_valid
    assert any("chest_pain_type" in e for e in report.errors)


def test_invalid_thal_text_is_error(valid_df):
    frame = valid_df.copy()
    frame.loc[0, "thal"] = "unknown_defect"
    report = dv.validate_schema(frame)
    assert not report.is_valid


def test_out_of_range_numeric_is_error(valid_df):
    frame = valid_df.copy()
    frame.loc[0, "age"] = 300  # outside [18, 100]
    report = dv.validate_schema(frame)
    assert not report.is_valid
    assert any("age" in e for e in report.errors)


def test_invalid_target_is_error(valid_df):
    frame = valid_df.copy()
    frame.loc[0, cfg.TARGET] = 2  # not in {0,1}
    report = dv.validate_schema(frame)
    assert not report.is_valid


def test_missing_values_warn_not_error(valid_df):
    frame = valid_df.copy()
    frame.loc[0, "serum_cholesterol_mg_per_dl"] = np.nan
    report = dv.validate_schema(frame)
    # Missing values are reported as warnings; not dropped, not a hard error.
    assert report.is_valid
    assert report.info["missing_values_total"] == 1
    assert any("Missing values" in w for w in report.warnings)


def test_duplicate_patient_id_is_error(valid_df):
    frame = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    report = dv.validate_schema(frame)
    assert not report.is_valid
    assert any("duplicate patient_id" in e.lower() for e in report.errors)


def test_duplicate_feature_rows_warn(valid_df):
    dup = valid_df.iloc[[0]].copy()
    dup["patient_id"] = "unique_id_x"
    frame = pd.concat([valid_df, dup], ignore_index=True)
    report = dv.validate_schema(frame)
    assert report.info["duplicate_feature_rows"] >= 1


def test_inference_payload_without_target(valid_df):
    frame = valid_df.drop(columns=[cfg.TARGET, "patient_id"])
    report = dv.validate_schema(frame, require_target=False)
    assert report.is_valid, report.to_text()


def test_detect_overlap_finds_shared_rows(valid_df):
    overlap = dv.detect_overlap(valid_df, valid_df)
    # Comparing a frame with itself -> all unique feature rows overlap.
    assert overlap["overlap_rows"] == overlap["unique_rows_a"]


def test_detect_overlap_independent_frames(valid_df):
    other = valid_df.copy()
    other["age"] = other["age"] + 100  # shifts out of real range but unique
    other = other[other["age"] <= 100] if False else other
    # Make them clearly disjoint on a shared feature.
    other["resting_blood_pressure"] = 999
    overlap = dv.detect_overlap(valid_df, other)
    assert overlap["overlap_rows"] == 0


def test_report_to_text_runs(valid_df):
    text = dv.validate_schema(valid_df).to_text()
    assert "Validation report" in text
