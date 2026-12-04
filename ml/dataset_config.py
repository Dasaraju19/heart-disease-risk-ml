"""Dataset paths, the feature schema, and UCI encoding rules.

Everything else in the package reads from here, so a schema or path change
happens in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping

# Paths are anchored to this file, so scripts work from any working directory.
PACKAGE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

CLEVELAND_PATH: Path = PROCESSED_DIR / "cleveland.csv"
UCI_MULTISITE_PATH: Path = PROCESSED_DIR / "uci_multisite.csv"
SYNTHETIC_PATH: Path = DATA_DIR / "synthetic" / "heart_synthetic.csv"


# --------------------------------------------------------------------------- #
# Dataset sources
# --------------------------------------------------------------------------- #
class DatasetKind(str, Enum):
    REAL = "real"
    SYNTHETIC = "synthetic"


@dataclass(frozen=True)
class DatasetSource:
    key: str
    kind: DatasetKind
    description: str
    path: Path
    clinical_training_allowed: bool = False


DATASET_SOURCES: dict[str, DatasetSource] = {
    "cleveland": DatasetSource(
        key="cleveland",
        kind=DatasetKind.REAL,
        description="UCI Heart Disease, Cleveland Clinic (303 patients).",
        path=CLEVELAND_PATH,
        clinical_training_allowed=True,
    ),
    "uci_multisite": DatasetSource(
        key="uci_multisite",
        kind=DatasetKind.REAL,
        description=(
            "UCI Heart Disease, all 4 hospitals (Cleveland, Hungary, "
            "Switzerland, VA Long Beach) with a 'site' column."
        ),
        path=UCI_MULTISITE_PATH,
        clinical_training_allowed=True,
    ),
    # Generated data for load-testing the API/app. Never used to train.
    "synthetic": DatasetSource(
        key="synthetic",
        kind=DatasetKind.SYNTHETIC,
        description="50k synthetic records for software testing only.",
        path=SYNTHETIC_PATH,
        clinical_training_allowed=False,
    ),
}

CLINICAL_TRAINING_SOURCES: frozenset[str] = frozenset(
    k for k, s in DATASET_SOURCES.items() if s.clinical_training_allowed
)


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
PATIENT_ID: str = "patient_id"
TARGET: str = "heart_disease_present"
SYNTHETIC_MARKER: str = "is_synthetic"
# Which hospital a record came from. Used for grouping, never as a feature.
SITE: str = "site"

NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "resting_blood_pressure",
    "serum_cholesterol_mg_per_dl",
    "max_heart_rate_achieved",
    "oldpeak_eq_st_depression",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "slope_of_peak_exercise_st_segment",
    "thal",
    "chest_pain_type",
    "num_major_vessels",
    "fasting_blood_sugar_gt_120_mg_per_dl",
    "resting_ekg_results",
    "sex",
    "exercise_induced_angina",
)

FEATURE_ORDER: tuple[str, ...] = (
    "slope_of_peak_exercise_st_segment",
    "thal",
    "resting_blood_pressure",
    "chest_pain_type",
    "num_major_vessels",
    "fasting_blood_sugar_gt_120_mg_per_dl",
    "resting_ekg_results",
    "serum_cholesterol_mg_per_dl",
    "oldpeak_eq_st_depression",
    "sex",
    "age",
    "max_heart_rate_achieved",
    "exercise_induced_angina",
)

ALLOWED_CATEGORICAL: Mapping[str, frozenset] = {
    "slope_of_peak_exercise_st_segment": frozenset({1, 2, 3}),
    "thal": frozenset({"normal", "fixed_defect", "reversible_defect"}),
    "chest_pain_type": frozenset({1, 2, 3, 4}),
    "num_major_vessels": frozenset({0, 1, 2, 3}),
    "fasting_blood_sugar_gt_120_mg_per_dl": frozenset({0, 1}),
    "resting_ekg_results": frozenset({0, 1, 2}),
    "sex": frozenset({0, 1}),
    "exercise_induced_angina": frozenset({0, 1}),
}

ALLOWED_TARGET: frozenset[int] = frozenset({0, 1})

# Plausibility ranges to catch impossible values, not clinical limits.
NUMERIC_RANGES: Mapping[str, tuple[float, float]] = {
    "age": (18, 100),
    "resting_blood_pressure": (80, 220),
    "serum_cholesterol_mg_per_dl": (80, 650),
    "max_heart_rate_achieved": (60, 220),
    # Negative values are real (ST elevation) in the Swiss and VA records.
    "oldpeak_eq_st_depression": (-3.0, 7.0),
}


# --------------------------------------------------------------------------- #
# UCI encoding
# --------------------------------------------------------------------------- #
UCI_COLUMN_RENAME: Mapping[str, str] = {
    "age": "age",
    "sex": "sex",
    "cp": "chest_pain_type",
    "trestbps": "resting_blood_pressure",
    "chol": "serum_cholesterol_mg_per_dl",
    "fbs": "fasting_blood_sugar_gt_120_mg_per_dl",
    "restecg": "resting_ekg_results",
    "thalach": "max_heart_rate_achieved",
    "exang": "exercise_induced_angina",
    "oldpeak": "oldpeak_eq_st_depression",
    "slope": "slope_of_peak_exercise_st_segment",
    "ca": "num_major_vessels",
    "thal": "thal",
    "num": TARGET,
}

# UCI stores thal as 3/6/7. Some Kaggle copies re-encode it as 1/2/3, which is
# why conversion refuses any other code instead of guessing.
THAL_UCI_NUMERIC_TO_TEXT: Mapping[int, str] = {
    3: "normal",
    6: "fixed_defect",
    7: "reversible_defect",
}

# site key -> (raw file name, patient_id prefix)
UCI_SITES: Mapping[str, tuple[str, str]] = {
    "cleveland": ("processed.cleveland.data", "UCICLV"),
    "hungary": ("processed.hungarian.data", "UCIHUN"),
    "switzerland": ("processed.switzerland.data", "UCISWI"),
    "va_long_beach": ("processed.va.data", "UCIVAL"),
}

# Outside Cleveland, 0 is used as a missing-value code for these columns
# (every Swiss cholesterol value is 0).
UCI_ZERO_MEANS_MISSING: tuple[str, ...] = (
    "serum_cholesterol_mg_per_dl",
    "resting_blood_pressure",
)

# Mostly missing outside Cleveland (ca ~98%, thal ~83-90%, slope ~50-65%).
# The "core" feature set leaves them out.
SPARSE_MULTISITE_FEATURES: tuple[str, ...] = (
    "num_major_vessels",
    "thal",
    "slope_of_peak_exercise_st_segment",
)
CORE_NUMERIC_FEATURES: tuple[str, ...] = NUMERIC_FEATURES
CORE_CATEGORICAL_FEATURES: tuple[str, ...] = tuple(
    c for c in CATEGORICAL_FEATURES if c not in SPARSE_MULTISITE_FEATURES
)


def binarize_uci_target(num_value: int) -> int:
    """Map UCI ``num`` (0 = no disease, 1-4 = disease) to 0/1."""
    if not isinstance(num_value, int) or isinstance(num_value, bool):
        raise TypeError(f"num must be an int, got {type(num_value).__name__}")
    if not 0 <= num_value <= 4:
        raise ValueError(f"UCI num outside 0-4: {num_value}")
    return 1 if num_value > 0 else 0


def get_source(key: str) -> DatasetSource:
    if key not in DATASET_SOURCES:
        raise KeyError(f"Unknown dataset source '{key}'. Known: {sorted(DATASET_SOURCES)}")
    return DATASET_SOURCES[key]
