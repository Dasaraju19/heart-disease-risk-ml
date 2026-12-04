"""Generate 50k synthetic heart disease records for software testing.

The records copy the shape of the real data (columns, types, ranges and a few
feature relationships) but are not real patients, and the labels carry no
clinical meaning. Use them to load-test the pipeline, API and app, never to
train or evaluate a model. Every row has ``is_synthetic = True``.

Run:
    python scripts/generate_synthetic_data.py
Output:
    data/synthetic/heart_synthetic.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
N_RECORDS = 50_000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic" / "heart_synthetic.csv"

FEATURE_ORDER = [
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
]
TARGET = "heart_disease_present"

# Ranges taken from the real data and widened slightly, so edge values get
# exercised without producing impossible numbers.
AGE_MIN, AGE_MAX = 29, 77
RBP_MIN, RBP_MAX = 90, 200          # resting_blood_pressure (mm Hg)
CHOL_MIN, CHOL_MAX = 120, 564       # serum_cholesterol_mg_per_dl
MHR_MIN, MHR_MAX = 90, 202          # max_heart_rate_achieved (bpm)
OLDPEAK_MIN, OLDPEAK_MAX = 0.0, 6.5  # oldpeak_eq_st_depression


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = N_RECORDS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Build the synthetic dataframe with reasonable feature relationships."""
    rng = np.random.default_rng(seed)

    # base demographics
    age = rng.normal(54, 9, n).clip(AGE_MIN, AGE_MAX).round().astype(int)
    # ~68% male in the real set; keep a similar skew.
    sex = rng.binomial(1, 0.68, n).astype(int)

    # Standardized age used to drive correlated features / risk.
    age_z = (age - age.mean()) / age.std()

    # a latent "risk" score drives the target AND several features
    # This creates realistic correlation structure instead of independent noise.
    risk = (
        0.9 * age_z
        + 0.5 * sex
        + rng.normal(0, 1.0, n)
    )
    risk_z = (risk - risk.mean()) / risk.std()

    # numeric features, nudged by age / risk
    resting_blood_pressure = (
        128 + 6 * age_z + 4 * risk_z + rng.normal(0, 14, n)
    ).clip(RBP_MIN, RBP_MAX).round().astype(int)

    serum_cholesterol = (
        245 + 10 * age_z + 12 * risk_z + rng.normal(0, 45, n)
    ).clip(CHOL_MIN, CHOL_MAX).round().astype(int)

    # Max heart rate decreases with age and risk.
    max_heart_rate_achieved = (
        150 - 10 * age_z - 12 * risk_z + rng.normal(0, 16, n)
    ).clip(MHR_MIN, MHR_MAX).round().astype(int)

    # ST depression increases with risk; right-skewed, floored at 0.
    oldpeak = (
        np.abs(0.9 + 1.0 * risk_z + rng.normal(0, 0.7, n))
    ).clip(OLDPEAK_MIN, OLDPEAK_MAX).round(1)

    # Fasting blood sugar > 120: ~15% prevalence, slightly higher with risk.
    fbs_p = _sigmoid(-2.0 + 0.4 * risk_z)
    fasting_blood_sugar = rng.binomial(1, fbs_p).astype(int)

    # categorical features (probabilities shift with risk)
    # chest_pain_type in {1,2,3,4}; higher types more common in higher risk.
    cp_logits = np.stack([
        0.2 - 0.6 * risk_z,   # type 1
        0.3 - 0.3 * risk_z,   # type 2
        0.3 + 0.1 * risk_z,   # type 3
        0.2 + 0.8 * risk_z,   # type 4
    ], axis=1)
    chest_pain_type = _sample_categorical(rng, cp_logits, labels=[1, 2, 3, 4])

    # thal in {normal, fixed_defect, reversible_defect}; defects rise with risk.
    thal_logits = np.stack([
        0.8 - 0.7 * risk_z,   # normal
        -0.6 + 0.2 * risk_z,  # fixed_defect
        0.1 + 0.9 * risk_z,   # reversible_defect
    ], axis=1)
    thal = _sample_categorical(
        rng, thal_logits, labels=["normal", "fixed_defect", "reversible_defect"]
    )

    # slope_of_peak_exercise_st_segment in {1,2,3}; higher with risk.
    slope_logits = np.stack([
        0.6 - 0.5 * risk_z,   # 1
        0.5 + 0.3 * risk_z,   # 2
        -0.8 + 0.6 * risk_z,  # 3
    ], axis=1)
    slope = _sample_categorical(rng, slope_logits, labels=[1, 2, 3])

    # num_major_vessels in {0,1,2,3}; higher with risk.
    nmv_logits = np.stack([
        0.9 - 0.7 * risk_z,   # 0
        0.3 + 0.2 * risk_z,   # 1
        -0.4 + 0.5 * risk_z,  # 2
        -0.9 + 0.7 * risk_z,  # 3
    ], axis=1)
    num_major_vessels = _sample_categorical(rng, nmv_logits, labels=[0, 1, 2, 3])

    # resting_ekg_results in {0,1,2}; mild association with risk.
    ekg_logits = np.stack([
        0.6 - 0.2 * risk_z,   # 0
        -1.2 + 0.1 * risk_z,  # 1 (rare in real data)
        0.5 + 0.3 * risk_z,   # 2
    ], axis=1)
    resting_ekg_results = _sample_categorical(rng, ekg_logits, labels=[0, 1, 2])

    # exercise_induced_angina: more likely with higher risk.
    eia_p = _sigmoid(-0.8 + 0.9 * risk_z)
    exercise_induced_angina = rng.binomial(1, eia_p).astype(int)

    # target
    # Target depends on the same latent risk + a few features, plus noise.
    # Intercept tuned to land near the real ~44% positive prevalence.
    target_logit = (
        -1.15
        + 1.1 * risk_z
        + 0.45 * (chest_pain_type == 4).astype(float)
        + 0.40 * (thal == "reversible_defect").astype(float)
        + 0.35 * num_major_vessels.astype(float)
        + 0.30 * exercise_induced_angina.astype(float)
        + 0.25 * oldpeak.astype(float)
        - 0.015 * (max_heart_rate_achieved.astype(float) - 150)
        + rng.normal(0, 0.8, n)
    )
    target_p = _sigmoid(target_logit)
    heart_disease_present = rng.binomial(1, target_p).astype(int)

    # unique synthetic patient IDs
    patient_id = [f"SYN{str(i).zfill(6)}" for i in range(n)]

    df = pd.DataFrame({
        "patient_id": patient_id,
        "slope_of_peak_exercise_st_segment": slope,
        "thal": thal,
        "resting_blood_pressure": resting_blood_pressure,
        "chest_pain_type": chest_pain_type,
        "num_major_vessels": num_major_vessels,
        "fasting_blood_sugar_gt_120_mg_per_dl": fasting_blood_sugar,
        "resting_ekg_results": resting_ekg_results,
        "serum_cholesterol_mg_per_dl": serum_cholesterol,
        "oldpeak_eq_st_depression": oldpeak,
        "sex": sex,
        "age": age,
        "max_heart_rate_achieved": max_heart_rate_achieved,
        "exercise_induced_angina": exercise_induced_angina,
        TARGET: heart_disease_present,
        # Explicit marker so no row can be mistaken for real data.
        "is_synthetic": True,
    })
    return df


def _sample_categorical(rng, logits: np.ndarray, labels: list) -> np.ndarray:
    """Vectorized categorical sampling from per-row logits."""
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    # Inverse-CDF sampling per row.
    cum = probs.cumsum(axis=1)
    u = rng.random(logits.shape[0])[:, None]
    idx = (u > cum).sum(axis=1)
    # Preserve native label dtype: ints stay integer, strings stay object.
    labels_arr = np.array(labels)
    return labels_arr[idx]


def main() -> None:
    df = generate(N_RECORDS, RANDOM_SEED)

    # Guarantee no duplicate rows. With a 50k continuous-feature set this is
    # already effectively impossible, but we enforce it explicitly.
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "patient_id"])
    if len(df) < before:
        # Regenerate IDs to stay contiguous after any drop (keeps IDs unique).
        df = df.reset_index(drop=True)
        df["patient_id"] = [f"SYN{str(i).zfill(6)}" for i in range(len(df))]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Synthetic dataset written to: {OUTPUT_PATH}")
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Target prevalence (positive): {df[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
