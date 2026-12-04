"""Loading datasets by source key.

Training code goes through :func:`load_for_clinical_training`, which refuses
synthetic data twice: by the source's policy and by scanning for the
``is_synthetic`` marker column.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import dataset_config as cfg


class SyntheticDataRejectedError(RuntimeError):
    """Synthetic rows reached the training path."""


class DatasetPolicyError(RuntimeError):
    """A source was used in a way its policy does not allow."""


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with the scripts in scripts/ (see README)."
        )
    return pd.read_csv(path)


def _assert_no_synthetic_marker(df: pd.DataFrame, context: str) -> None:
    if cfg.SYNTHETIC_MARKER in df.columns and df[cfg.SYNTHETIC_MARKER].astype(bool).any():
        raise SyntheticDataRejectedError(
            f"Synthetic records found while loading {context}."
        )


def load_source(key: str) -> pd.DataFrame:
    """Read a registered source as-is (no policy check)."""
    return _read_csv(cfg.get_source(key).path)


def load_cleveland() -> pd.DataFrame:
    df = load_source("cleveland")
    _assert_no_synthetic_marker(df, "cleveland")
    return df


def load_uci_multisite() -> pd.DataFrame:
    """All four UCI hospitals. Includes Cleveland, so never stack it with
    :func:`load_cleveland`."""
    df = load_source("uci_multisite")
    _assert_no_synthetic_marker(df, "uci_multisite")
    return df


def load_synthetic() -> pd.DataFrame:
    """Synthetic records for app/API testing. Keeps the ``is_synthetic`` column."""
    return load_source("synthetic")


def load_for_clinical_training(source_key: str) -> pd.DataFrame:
    """Load a source for model training, rejecting anything synthetic."""
    source = cfg.get_source(source_key)
    if source_key not in cfg.CLINICAL_TRAINING_SOURCES or source.kind is cfg.DatasetKind.SYNTHETIC:
        raise DatasetPolicyError(
            f"'{source_key}' cannot be used for training. "
            f"Allowed: {sorted(cfg.CLINICAL_TRAINING_SOURCES)}."
        )
    df = load_source(source_key)
    _assert_no_synthetic_marker(df, source_key)
    return df


def split_features_target(
    df: pd.DataFrame, drop_extra: tuple[str, ...] = ()
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y), dropping the id, target, site and synthetic marker."""
    if cfg.TARGET not in df.columns:
        raise KeyError(f"Target column '{cfg.TARGET}' missing.")
    drop = {cfg.PATIENT_ID, cfg.TARGET, cfg.SYNTHETIC_MARKER, cfg.SITE, *drop_extra}
    x = df[[c for c in df.columns if c not in drop]].copy()
    return x, df[cfg.TARGET].copy()
