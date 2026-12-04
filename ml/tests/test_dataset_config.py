"""Tests for dataset_config: registry, policy, and encoding helpers."""

from __future__ import annotations

import pytest

from ml import dataset_config as cfg


def test_synthetic_not_allowed_for_clinical_training():
    assert "synthetic" not in cfg.CLINICAL_TRAINING_SOURCES
    assert cfg.DATASET_SOURCES["synthetic"].clinical_training_allowed is False


def test_real_sources_allowed_for_clinical_training():
    assert "cleveland" in cfg.CLINICAL_TRAINING_SOURCES
    assert "uci_multisite" in cfg.CLINICAL_TRAINING_SOURCES


def test_feature_order_has_13_features():
    assert len(cfg.FEATURE_ORDER) == 13
    assert set(cfg.NUMERIC_FEATURES) | set(cfg.CATEGORICAL_FEATURES) == set(cfg.FEATURE_ORDER)


def test_get_source_unknown_raises():
    with pytest.raises(KeyError):
        cfg.get_source("does_not_exist")


@pytest.mark.parametrize("num,expected", [(0, 0), (1, 1), (2, 1), (3, 1), (4, 1)])
def test_binarize_uci_target_valid(num, expected):
    assert cfg.binarize_uci_target(num) == expected


@pytest.mark.parametrize("bad", [-1, 5, 99])
def test_binarize_uci_target_out_of_range(bad):
    with pytest.raises(ValueError):
        cfg.binarize_uci_target(bad)


def test_binarize_uci_target_rejects_bool():
    with pytest.raises(TypeError):
        cfg.binarize_uci_target(True)  # type: ignore[arg-type]


def test_thal_map_matches_uci_encoding():
    assert cfg.THAL_UCI_NUMERIC_TO_TEXT == {3: "normal", 6: "fixed_defect", 7: "reversible_defect"}
