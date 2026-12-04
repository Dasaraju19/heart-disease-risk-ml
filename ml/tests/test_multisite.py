"""Tests for the 4-site UCI collection: config, loader, cleaning, preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import data_loader as dl
from ml import data_validation as dv
from ml import dataset_config as cfg
from ml import preprocessing as pp


def _with_sites(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[cfg.SITE] = ["cleveland", "hungary"] * (len(out) // 2) + ["va_long_beach"] * (len(out) % 2)
    return out


def test_multisite_source_is_clinical_and_registered():
    assert "uci_multisite" in cfg.CLINICAL_TRAINING_SOURCES
    assert set(cfg.UCI_SITES) == {"cleveland", "hungary", "switzerland", "va_long_beach"}
    prefixes = [p for _, p in cfg.UCI_SITES.values()]
    assert len(set(prefixes)) == len(prefixes)


def test_core_features_exclude_sparse_columns():
    for col in cfg.SPARSE_MULTISITE_FEATURES:
        assert col not in cfg.CORE_CATEGORICAL_FEATURES
        assert col not in cfg.CORE_NUMERIC_FEATURES
    assert len(cfg.CORE_NUMERIC_FEATURES) + len(cfg.CORE_CATEGORICAL_FEATURES) == 10


def test_replace_zero_with_missing_only_touches_listed_columns(valid_df):
    frame = valid_df.copy()
    frame.loc[0, "serum_cholesterol_mg_per_dl"] = 0
    frame.loc[1, "resting_blood_pressure"] = 0
    frame.loc[2, "oldpeak_eq_st_depression"] = 0.0  # a real 0, must stay
    out = pp.replace_zero_with_missing(frame)
    assert np.isnan(out.loc[0, "serum_cholesterol_mg_per_dl"])
    assert np.isnan(out.loc[1, "resting_blood_pressure"])
    assert out.loc[2, "oldpeak_eq_st_depression"] == 0.0
    # Input is not mutated.
    assert frame.loc[0, "serum_cholesterol_mg_per_dl"] == 0


def test_split_features_target_drops_site(valid_df):
    x, _ = dl.split_features_target(_with_sites(valid_df))
    assert cfg.SITE not in x.columns
    assert list(x.columns) == list(cfg.FEATURE_ORDER)


def test_negative_oldpeak_is_valid(valid_df):
    frame = valid_df.copy()
    frame.loc[0, "oldpeak_eq_st_depression"] = -1.5
    report = dv.validate_schema(frame, source_label="neg-oldpeak")
    assert report.is_valid, report.to_text()


def test_preprocessor_core_subset_with_missing_indicators(valid_df):
    frame = valid_df.copy().astype({"serum_cholesterol_mg_per_dl": float})
    frame.loc[0, "serum_cholesterol_mg_per_dl"] = np.nan
    x, _ = dl.split_features_target(frame)
    pre = pp.build_preprocessor(
        scale_numeric=True,
        numeric_features=cfg.CORE_NUMERIC_FEATURES,
        categorical_features=cfg.CORE_CATEGORICAL_FEATURES,
        add_missing_indicator=True,
    )
    out = pre.fit_transform(x)
    names = list(pre.get_feature_names_out())
    assert not any("thal" in n or "num_major_vessels" in n or "slope" in n for n in names)
    assert any(n.startswith("num__missingindicator_serum") for n in names)
    assert out.shape[0] == len(x)
    assert not np.isnan(np.asarray(out, dtype=float)).any()


def test_default_preprocessor_unchanged(valid_df):
    x, _ = dl.split_features_target(valid_df)
    names = pp.build_preprocessor().fit(x).get_feature_names_out()
    assert not any("missingindicator" in n for n in names)


def test_load_uci_multisite_via_clinical_gate(tmp_path, monkeypatch, valid_df):
    path = tmp_path / "uci_multisite.csv"
    _with_sites(valid_df).to_csv(path, index=False)
    source = cfg.DATASET_SOURCES["uci_multisite"]
    monkeypatch.setitem(
        cfg.DATASET_SOURCES, "uci_multisite",
        cfg.DatasetSource(**{**source.__dict__, "path": path}),
    )
    df = dl.load_for_clinical_training("uci_multisite")
    assert len(df) == len(valid_df)
    assert cfg.SITE in df.columns


def test_load_uci_multisite_rejects_synthetic_rows(tmp_path, monkeypatch, valid_df):
    path = tmp_path / "uci_multisite.csv"
    frame = _with_sites(valid_df)
    frame[cfg.SYNTHETIC_MARKER] = True
    frame.to_csv(path, index=False)
    source = cfg.DATASET_SOURCES["uci_multisite"]
    monkeypatch.setitem(
        cfg.DATASET_SOURCES, "uci_multisite",
        cfg.DatasetSource(**{**source.__dict__, "path": path}),
    )
    with pytest.raises(dl.SyntheticDataRejectedError):
        dl.load_for_clinical_training("uci_multisite")
