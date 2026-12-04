"""Convert the raw UCI Heart Disease files into model-ready CSVs.

Inputs in ``data/raw/`` (14 columns, no header, '?' = missing):

    processed.cleveland.data    303 patients  Cleveland Clinic
    processed.hungarian.data    294 patients  Hungarian Institute of Cardiology
    processed.switzerland.data  123 patients  University Hospitals Zurich/Basel
    processed.va.data           200 patients  VA Medical Center, Long Beach

Source: https://archive.ics.uci.edu/dataset/45/heart+disease (CC BY 4.0)

Outputs in ``data/processed/``:
    uci_multisite.csv  all four hospitals, with a ``site`` column
    cleveland.csv      Cleveland only (used by the baseline model)

Cleaning, each step printed:
1. '?' becomes NaN.
2. A 0 for cholesterol or resting blood pressure becomes NaN. Outside
   Cleveland, 0 is a missing-value code, not a measurement.
3. Exact duplicate rows within a hospital are dropped, so the same patient
   can't land in both a training and a validation fold.
4. Column names and codes are converted to the project schema.

Run:
    python scripts/prepare_data.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import data_validation as dv  # noqa: E402
from ml import dataset_config as cfg  # noqa: E402
from ml import preprocessing as pp  # noqa: E402

UCI_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal", "num",
]
RAW_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"


def load_site(site: str) -> pd.DataFrame:
    """Read one hospital's raw file and convert it to the project schema."""
    file_name, prefix = cfg.UCI_SITES[site]
    path = cfg.RAW_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download it from {RAW_URL}")

    raw = pd.read_csv(path, header=None, names=UCI_COLUMNS, na_values="?")
    n_raw = len(raw)
    dups = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().reset_index(drop=True)

    df = pp.convert_uci_to_schema(raw)
    zeros = {c: int((df[c] == 0).sum()) for c in cfg.UCI_ZERO_MEANS_MISSING}
    df = pp.replace_zero_with_missing(df)

    df.insert(0, cfg.PATIENT_ID, [f"{prefix}{i:04d}" for i in range(len(df))])
    df[cfg.SITE] = site

    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    print(f"[{site}] {file_name} (sha256 {sha}...)")
    print(f"    rows {n_raw} -> {len(df)} (duplicates dropped: {dups}), "
          f"zeros -> NaN: {zeros}, disease rate {df[cfg.TARGET].mean():.3f}")
    return df


def main() -> None:
    combined = pd.concat([load_site(s) for s in cfg.UCI_SITES], ignore_index=True)
    combined = combined[[cfg.PATIENT_ID, *cfg.FEATURE_ORDER, cfg.TARGET, cfg.SITE]]

    report = dv.validate_schema(combined, source_label="uci_multisite")
    print()
    print(report.to_text())
    if not report.is_valid:
        raise SystemExit("Validation failed; nothing written.")

    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(cfg.UCI_MULTISITE_PATH, index=False)
    cleveland = combined[combined[cfg.SITE] == "cleveland"].drop(columns=cfg.SITE)
    cleveland.to_csv(cfg.CLEVELAND_PATH, index=False)

    print(f"\nWrote {cfg.UCI_MULTISITE_PATH.name} {combined.shape} "
          f"and {cfg.CLEVELAND_PATH.name} {cleveland.shape}")
    summary = combined.groupby(cfg.SITE).agg(
        n=(cfg.TARGET, "size"), disease_rate=(cfg.TARGET, "mean"))
    print(summary.round(3).to_string())

    print("\nMissing % by site:")
    miss = (combined.drop(columns=[cfg.PATIENT_ID, cfg.TARGET])
            .groupby(cfg.SITE).agg(lambda s: s.isna().mean() * 100))
    print(miss.loc[:, (miss > 0).any()].round(1).to_string())


if __name__ == "__main__":
    main()
