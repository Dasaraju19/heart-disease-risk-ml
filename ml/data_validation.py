"""Schema and data-quality checks.

``validate_schema`` checks columns, types, ranges, categories, target values,
missing values and duplicates, and returns a readable report. It never
modifies or drops rows. ``detect_overlap`` finds identical rows shared by two
datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from pandas.api import types as pdt

from . import dataset_config as cfg


@dataclass
class ValidationReport:
    """Result of validating one dataframe."""

    source_label: str
    n_rows: int = 0
    n_cols: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict[str, object] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def to_text(self) -> str:
        lines = [
            f"Validation report: {self.source_label}",
            f"  rows={self.n_rows}  cols={self.n_cols}  "
            f"valid={self.is_valid}",
        ]
        if self.info:
            lines.append("  info:")
            for k, v in self.info.items():
                lines.append(f"    - {k}: {v}")
        if self.warnings:
            lines.append(f"  warnings ({len(self.warnings)}):")
            lines.extend(f"    ! {w}" for w in self.warnings)
        if self.errors:
            lines.append(f"  errors ({len(self.errors)}):")
            lines.extend(f"    x {e}" for e in self.errors)
        else:
            lines.append("  errors (0): none")
        return "\n".join(lines)


def validate_schema(
    df: pd.DataFrame,
    *,
    source_label: str = "dataset",
    require_target: bool = True,
) -> ValidationReport:
    """Validate ``df`` against the canonical schema.

    Parameters
    ----------
    require_target:
        When True, the target column must be present and valid. Set False when
        validating an inference payload (features only).
    """
    report = ValidationReport(
        source_label=source_label, n_rows=len(df), n_cols=df.shape[1]
    )

    # required feature columns
    missing_cols = [c for c in cfg.FEATURE_ORDER if c not in df.columns]
    if missing_cols:
        report.add_error(f"Missing required feature columns: {missing_cols}")

    if require_target and cfg.TARGET not in df.columns:
        report.add_error(f"Missing target column: '{cfg.TARGET}'")

    present = set(df.columns)

    # missing values
    checkable = [c for c in cfg.FEATURE_ORDER if c in present]
    if require_target and cfg.TARGET in present:
        checkable = checkable + [cfg.TARGET]
    null_counts = {c: int(df[c].isnull().sum()) for c in checkable}
    total_nulls = sum(null_counts.values())
    report.info["missing_values_total"] = total_nulls
    if total_nulls:
        offenders = {c: n for c, n in null_counts.items() if n}
        report.add_warning(
            f"Missing values (kept): {offenders}"
        )

    # numeric dtype + range
    for col in cfg.NUMERIC_FEATURES:
        if col not in present:
            continue
        series = df[col]
        if not pdt.is_numeric_dtype(series):
            report.add_error(f"Column '{col}' must be numeric, got {series.dtype}")
            continue
        lo, hi = cfg.NUMERIC_RANGES[col]
        non_null = series.dropna()
        out_of_range = non_null[(non_null < lo) | (non_null > hi)]
        if len(out_of_range):
            report.add_error(
                f"Column '{col}' has {len(out_of_range)} value(s) outside "
                f"plausible range [{lo}, {hi}]; "
                f"e.g. {sorted(out_of_range.unique())[:3]}"
            )

    # categorical allowed values
    for col, allowed in cfg.ALLOWED_CATEGORICAL.items():
        if col not in present:
            continue
        observed = set(df[col].dropna().unique())
        invalid = observed - set(allowed)
        if invalid:
            report.add_error(
                f"Column '{col}' has invalid categories {sorted(map(str, invalid))}; "
                f"allowed={sorted(map(str, allowed))}"
            )

    # target values
    if require_target and cfg.TARGET in present:
        observed = set(df[cfg.TARGET].dropna().unique())
        invalid = observed - set(cfg.ALLOWED_TARGET)
        if invalid:
            report.add_error(
                f"Target '{cfg.TARGET}' has invalid values "
                f"{sorted(map(str, invalid))}; allowed={sorted(cfg.ALLOWED_TARGET)}"
            )
        else:
            dist = df[cfg.TARGET].value_counts().sort_index().to_dict()
            report.info["target_distribution"] = dist

    # duplicates
    feature_cols = [c for c in cfg.FEATURE_ORDER if c in present]
    if feature_cols:
        dup_feature_rows = int(df.duplicated(subset=feature_cols).sum())
        report.info["duplicate_feature_rows"] = dup_feature_rows
        if dup_feature_rows:
            report.add_warning(
                f"{dup_feature_rows} duplicate feature row(s); check before training."
            )
    if cfg.PATIENT_ID in present:
        dup_ids = int(df[cfg.PATIENT_ID].duplicated().sum())
        report.info["duplicate_patient_ids"] = dup_ids
        if dup_ids:
            report.add_error(f"{dup_ids} duplicate patient_id(s) detected.")

    return report


def detect_overlap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    on: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Count identical feature rows shared by two datasets.

    Matching ids or row counts are not evidence of independence; only exact
    feature-row matches are counted.
    """
    if on is None:
        shared = [c for c in cfg.FEATURE_ORDER if c in df_a.columns and c in df_b.columns]
    else:
        shared = list(on)
    if not shared:
        return {"shared_columns": [], "overlap_rows": 0, "note": "no shared columns"}

    a = df_a[shared].drop_duplicates()
    b = df_b[shared].drop_duplicates()
    merged = a.merge(b, on=shared, how="inner")
    return {
        "shared_columns": shared,
        "unique_rows_a": int(len(a)),
        "unique_rows_b": int(len(b)),
        "overlap_rows": int(len(merged)),
        "overlap_sample": merged.head(3).to_dict(orient="records"),
    }
