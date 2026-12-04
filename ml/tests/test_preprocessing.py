"""Tests for preprocessing: leakage-safe fit/transform and UCI conversion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import preprocessing as pp
from ml import dataset_config as cfg
from ml import data_loader as dl


def _features_only(valid_df: pd.DataFrame) -> pd.DataFrame:
    x, _ = dl.split_features_target(valid_df)
    return x


def test_scaled_preprocessor_fit_transform_shapes(valid_df):
    x = _features_only(valid_df)
    pre = pp.build_preprocessor(scale_numeric=True)
    out = pre.fit_transform(x)
    assert out.shape[0] == len(x)
    assert out.shape[1] > 0


def _num_pipeline(pre):
    """Extract the 'num' sub-pipeline from a ColumnTransformer's 3-tuples."""
    for name, transformer, _cols in pre.transformers:
        if name == "num":
            return transformer
    raise AssertionError("no 'num' transformer found")


def test_tree_preprocessor_has_no_scaler(valid_df):
    pre = pp.build_preprocessor(scale_numeric=False)
    step_names = [name for name, _ in _num_pipeline(pre).steps]
    assert "scaler" not in step_names
    assert "imputer" in step_names


def test_scaled_preprocessor_has_scaler():
    pre = pp.build_preprocessor(scale_numeric=True)
    step_names = [name for name, _ in _num_pipeline(pre).steps]
    assert "scaler" in step_names


def test_no_leakage_scaler_uses_only_training_stats(valid_df):
    """Scaler statistics must come from the fit (train) data only.

    Fit on a training slice, then transform a test slice. The transform must
    use the TRAIN mean/std, so a test row equal to the train mean maps to ~0.
    """
    x = _features_only(valid_df)
    train = x.iloc[:4].copy()
    pre = pp.build_preprocessor(scale_numeric=True)
    pre.fit(train)

    scaler = dict(pre.named_transformers_["num"].steps)["scaler"]
    train_mean = train[list(cfg.NUMERIC_FEATURES)].mean().to_numpy()
    # Scaler learned the training mean (within float tolerance).
    assert np.allclose(scaler.mean_, train_mean, rtol=1e-6, atol=1e-6)

    # A synthetic row at the train mean should transform numeric parts to ~0.
    probe = train.iloc[[0]].copy()
    for col in cfg.NUMERIC_FEATURES:
        probe[col] = train[col].mean()
    out = pre.transform(probe)
    # First len(numeric) columns are the scaled numeric block.
    n_num = len(cfg.NUMERIC_FEATURES)
    assert np.allclose(np.asarray(out)[0, :n_num], 0.0, atol=1e-6)


def test_unknown_category_handled_without_error(valid_df):
    """OneHotEncoder(handle_unknown='ignore') must tolerate unseen categories."""
    x = _features_only(valid_df)
    pre = pp.build_preprocessor(scale_numeric=True)
    pre.fit(x.iloc[:3])
    # Introduce an unseen (but schema-valid) category in the transform set.
    probe = x.iloc[[0]].copy()
    probe["thal"] = "reversible_defect"
    # Should transform without raising.
    pre.transform(probe)


def test_imputer_fills_missing_numeric(valid_df):
    x = _features_only(valid_df)
    x = x.copy()
    x.loc[x.index[0], "serum_cholesterol_mg_per_dl"] = np.nan
    pre = pp.build_preprocessor(scale_numeric=False)
    out = pre.fit_transform(x)
    assert not np.isnan(np.asarray(out, dtype=float)).any()


def test_convert_uci_to_schema(raw_uci_df):
    out = pp.convert_uci_to_schema(raw_uci_df)
    # Renamed columns present.
    for col in cfg.FEATURE_ORDER:
        assert col in out.columns, col
    assert cfg.TARGET in out.columns
    # thal numeric -> text.
    assert set(out["thal"]) <= {"normal", "fixed_defect", "reversible_defect"}
    # num 0/3/1 -> 0/1/1.
    assert out[cfg.TARGET].tolist() == [0, 1, 1]


def test_convert_uci_rejects_unknown_thal(raw_uci_df):
    bad = raw_uci_df.copy()
    bad.loc[0, "thal"] = 99
    with pytest.raises(ValueError):
        pp.convert_uci_to_schema(bad)


def test_converted_uci_passes_validation(raw_uci_df):
    from ml import data_validation as dv
    out = pp.convert_uci_to_schema(raw_uci_df)
    report = dv.validate_schema(out, source_label="converted_uci")
    assert report.is_valid, report.to_text()
