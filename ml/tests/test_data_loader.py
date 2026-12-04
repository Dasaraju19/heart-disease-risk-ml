"""Tests for data_loader: synthetic rejection, policy enforcement, separation."""

from __future__ import annotations

import pandas as pd
import pytest

from ml import data_loader as dl
from ml import dataset_config as cfg


def test_clinical_training_rejects_synthetic_source():
    with pytest.raises(dl.DatasetPolicyError):
        dl.load_for_clinical_training("synthetic")


def test_clinical_training_rejects_unknown_source():
    with pytest.raises(KeyError):
        dl.load_for_clinical_training("nope")


def test_assert_no_synthetic_marker_blocks_flagged_rows(valid_df):
    flagged = valid_df.copy()
    flagged[cfg.SYNTHETIC_MARKER] = True
    with pytest.raises(dl.SyntheticDataRejectedError):
        dl._assert_no_synthetic_marker(flagged, "unit-test")


def test_assert_no_synthetic_marker_allows_clean_frame(valid_df):
    # No marker column -> should not raise.
    dl._assert_no_synthetic_marker(valid_df, "unit-test")


def test_assert_no_synthetic_marker_allows_all_false(valid_df):
    frame = valid_df.copy()
    frame[cfg.SYNTHETIC_MARKER] = False
    dl._assert_no_synthetic_marker(frame, "unit-test")


def test_split_features_target_drops_id_target_and_marker(valid_df):
    frame = valid_df.copy()
    frame[cfg.SYNTHETIC_MARKER] = False
    x, y = dl.split_features_target(frame)
    assert cfg.PATIENT_ID not in x.columns
    assert cfg.TARGET not in x.columns
    assert cfg.SYNTHETIC_MARKER not in x.columns
    assert list(x.columns) == [c for c in cfg.FEATURE_ORDER]
    assert y.name == cfg.TARGET
    assert len(y) == len(frame)


def test_split_features_target_missing_target_raises(valid_df):
    frame = valid_df.drop(columns=[cfg.TARGET])
    with pytest.raises(KeyError):
        dl.split_features_target(frame)


def test_missing_file_raises_clear_error(tmp_path, monkeypatch):
    source = cfg.DATASET_SOURCES["cleveland"]
    monkeypatch.setitem(
        cfg.DATASET_SOURCES, "cleveland",
        cfg.DatasetSource(**{**source.__dict__, "path": tmp_path / "missing.csv"}),
    )
    with pytest.raises(FileNotFoundError):
        dl.load_cleveland()
