"""Preprocessing pipelines and UCI conversion helpers.

Builders return unfitted transformers, so imputation, scaling and encoding are
learned only from the training fold inside a Pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import dataset_config as cfg


def build_preprocessor(
    *,
    scale_numeric: bool = True,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
    add_missing_indicator: bool = False,
) -> ColumnTransformer:
    """Build an unfitted preprocessing ColumnTransformer.

    Parameters
    ----------
    scale_numeric:
        If True, apply ``StandardScaler`` to numeric features (for
        scale-sensitive models). If False, skip scaling (for tree models).
    numeric_features, categorical_features:
        Feature subsets to use. Default: the full canonical 13-feature schema.
    add_missing_indicator:
        If True, imputers also emit a binary "was missing" column per feature
        that had missing values during fit. Useful for multi-site data where
        missingness itself differs by hospital.
    """
    num_cols = list(cfg.NUMERIC_FEATURES if numeric_features is None else numeric_features)
    cat_cols = list(
        cfg.CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    )

    numeric_steps: list = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_missing_indicator))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent",
                                  add_indicator=add_missing_indicator)),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )


def replace_zero_with_missing(
    df: pd.DataFrame, columns: Sequence[str] = cfg.UCI_ZERO_MEANS_MISSING
) -> pd.DataFrame:
    """Return a copy where a literal 0 in ``columns`` becomes NaN.

    The non-Cleveland UCI files use 0 as a missing-value code for cholesterol
    and resting blood pressure. A 0 there is physiologically impossible.
    """
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col].mask(out[col] == 0)
    return out


def convert_uci_to_schema(df_uci: pd.DataFrame) -> pd.DataFrame:
    """Rename UCI columns, map thal 3/6/7 to text and binarize ``num``.

    Raises ``ValueError`` on unexpected thal codes or ``num`` outside 0-4
    rather than guessing at a different encoding.
    """
    df = df_uci.copy()

    rename = {k: v for k, v in cfg.UCI_COLUMN_RENAME.items() if k in df.columns}
    df = df.rename(columns=rename)

    if "thal" in df.columns and pd.api.types.is_numeric_dtype(df["thal"]):
        unknown = set(df["thal"].dropna().unique()) - set(cfg.THAL_UCI_NUMERIC_TO_TEXT)
        if unknown:
            raise ValueError(
                f"Unexpected thal codes {sorted(unknown)}; expected 3, 6 or 7."
            )
        df["thal"] = df["thal"].map(cfg.THAL_UCI_NUMERIC_TO_TEXT)

    if cfg.TARGET in df.columns and pd.api.types.is_numeric_dtype(df[cfg.TARGET]):
        bad = df[cfg.TARGET].dropna()
        out_of_range = bad[(bad < 0) | (bad > 4)]
        if len(out_of_range):
            raise ValueError(
                f"UCI num has out-of-range values: {sorted(out_of_range.unique())}"
            )
        df[cfg.TARGET] = (df[cfg.TARGET] > 0).astype(int)

    return df
