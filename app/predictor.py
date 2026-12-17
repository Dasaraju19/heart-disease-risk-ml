"""Scoring one patient with the saved v2 model.

The API and the Streamlit screen both go through ``Predictor``, so they
validate, impute, threshold and explain in exactly the same way.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from ml import dataset_config as cfg
from ml.data_validation import validate_schema
from ml.explain import PipelineExplainer

NEW_SITE = "new"
REQUIRED = ("age", "sex", "chest_pain_type")
HIGH_RISK = 0.70

LABELS = {
    "age": "Age",
    "sex": "Sex",
    "chest_pain_type": "Chest pain type",
    "resting_blood_pressure": "Resting blood pressure",
    "serum_cholesterol_mg_per_dl": "Cholesterol",
    "fasting_blood_sugar_gt_120_mg_per_dl": "Fasting blood sugar > 120",
    "resting_ekg_results": "Resting ECG",
    "max_heart_rate_achieved": "Max heart rate",
    "exercise_induced_angina": "Exercise-induced angina",
    "oldpeak_eq_st_depression": "ST depression",
}


class InvalidPatient(ValueError):
    """The input cannot be scored. ``errors`` lists what to fix."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class Prediction:
    probability: float
    threshold: float
    site: str
    decision: str
    risk_band: str
    imputed: dict[str, float] = field(default_factory=dict)
    explanation: list[dict] = field(default_factory=list)
    base_log_odds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _plain(v):
    return v.item() if hasattr(v, "item") else v


def default_model_dir() -> Path:
    """``HEART_MODEL_DIR`` if set, else the version in models/current_model.json."""
    env = os.environ.get("HEART_MODEL_DIR")
    if env:
        return Path(env)
    pointer = cfg.PROJECT_ROOT / "models" / "current_model.json"
    if not pointer.exists():
        raise FileNotFoundError(
            "No trained model found. Run: python scripts/train_model_v2.py"
        )
    rel = json.loads(pointer.read_text(encoding="utf-8"))["model_dir"]
    return cfg.PROJECT_ROOT / Path(rel.replace("\\", "/"))


def train_if_missing() -> None:
    """Train the v2 model if there is none yet (e.g. a fresh cloud deploy)."""
    try:
        default_model_dir()
    except FileNotFoundError:
        script = cfg.PROJECT_ROOT / "scripts" / "train_model_v2.py"
        subprocess.run([sys.executable, str(script), "--force"], cwd=cfg.PROJECT_ROOT, check=True)


class Predictor:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.pipeline = joblib.load(model_dir / "model.joblib")
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        background = pd.read_csv(model_dir / "shap_background.csv")
        self.explainer = PipelineExplainer(self.pipeline, background)
        self.features: list[str] = self.explainer.features
        self.fill_values = self._fill_values()

    @classmethod
    def load(cls) -> "Predictor":
        return cls(default_model_dir())

    def _fill_values(self) -> dict[str, float]:
        """Value the fitted imputers use for each feature when it is blank."""
        pre = self.pipeline.named_steps["preprocessor"]
        fill = {}
        for name, trans, cols in pre.transformers_:
            if name == "remainder":
                continue
            for col, value in zip(cols, trans.named_steps["imputer"].statistics_):
                fill[col] = _plain(value)
        return fill

    @property
    def sites(self) -> list[str]:
        return list(self.metadata["thresholds"]["by_site"])

    def threshold_for(self, site: str) -> float:
        thresholds = self.metadata["thresholds"]
        if site == NEW_SITE:
            return thresholds["default"]
        if site not in thresholds["by_site"]:
            raise InvalidPatient([f"Unknown site '{site}'. Use one of {self.sites + [NEW_SITE]}"])
        return thresholds["by_site"][site]

    def _frame(self, patient: dict) -> pd.DataFrame:
        errors = []
        unknown = sorted(set(patient) - set(self.features))
        if unknown:
            errors.append(f"Unknown fields: {unknown}")
        for col in REQUIRED:
            if patient.get(col) is None:
                errors.append(f"'{col}' is required")
        if errors:
            raise InvalidPatient(errors)

        row = {col: patient.get(col) for col in cfg.FEATURE_ORDER}
        df = pd.DataFrame([row])
        for col in cfg.NUMERIC_FEATURES:
            try:
                df[col] = pd.to_numeric(df[col]).astype(float)
            except (TypeError, ValueError):
                errors.append(f"'{col}' must be a number")
        if errors:
            raise InvalidPatient(errors)

        report = validate_schema(df, source_label="patient", require_target=False)
        if not report.is_valid:
            raise InvalidPatient(report.errors)
        return df

    def predict(self, patient: dict, site: str = NEW_SITE, top: int | None = None) -> Prediction:
        threshold = self.threshold_for(site)
        df = self._frame(patient)

        probability = float(self.pipeline.predict_proba(df)[0, 1])
        refer = probability >= threshold
        band = "high" if probability >= HIGH_RISK else "elevated" if refer else "low"
        imputed = {
            f: self.fill_values[f] for f in self.features
            if f in self.fill_values and pd.isna(df.iloc[0][f])
        }
        explanation = self.explainer.explain_one(df, top=top or len(self.features))
        for item in explanation:
            item["label"] = LABELS.get(item["feature"], item["feature"])

        warnings = []
        if site == NEW_SITE:
            warnings.append(
                "New hospital: this threshold was set on other hospitals. "
                "Re-set it on a few dozen labelled local patients before screening."
            )
        if imputed:
            warnings.append(f"{len(imputed)} value(s) not recorded; filled from training data.")

        return Prediction(
            probability=round(probability, 4),
            threshold=threshold,
            site=site,
            decision="refer" if refer else "below_threshold",
            risk_band=band,
            imputed=imputed,
            explanation=explanation,
            base_log_odds=round(self.explainer.base_value, 4),
            warnings=warnings,
        )

    def model_info(self) -> dict:
        m = self.metadata
        return {
            "model": m["model_name"],
            "version": m["model_version"],
            "trained_utc": m["trained_utc"],
            "features": self.features,
            "required_features": list(REQUIRED),
            "hyperparameters": m["hyperparameters"],
            "trained_on": m["dataset"],
            "thresholds": m["thresholds"],
            "held_out_site_performance": m["held_out_site_performance"],
            "limitations": m.get("limitations", []),
            "disclaimer": m.get("clinical_disclaimer", ""),
        }

