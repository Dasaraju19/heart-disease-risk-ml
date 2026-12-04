# Data Dictionary

The code version of this lives in `ml/dataset_config.py`.

## Columns

| Column | Type | Values | Description |
|---|---|---|---|
| `patient_id` | string | e.g. `UCICLV0000` | Record id; the prefix shows the hospital. Not a feature. |
| `age` | number | 18–100 | Age in years |
| `sex` | 0/1 | 1 = male, 0 = female | |
| `chest_pain_type` | 1–4 | 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic | |
| `resting_blood_pressure` | number | 80–220 | Resting blood pressure (mm Hg) |
| `serum_cholesterol_mg_per_dl` | number | 80–650 | Serum cholesterol (mg/dl) |
| `fasting_blood_sugar_gt_120_mg_per_dl` | 0/1 | | Fasting blood sugar above 120 mg/dl |
| `resting_ekg_results` | 0–2 | 0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy | Resting ECG |
| `max_heart_rate_achieved` | number | 60–220 | Peak heart rate in the exercise test (bpm) |
| `exercise_induced_angina` | 0/1 | | Chest pain during exercise |
| `oldpeak_eq_st_depression` | number | -3 to 7 | ST depression during exercise relative to rest; negative means elevation |
| `slope_of_peak_exercise_st_segment` | 1–3 | 1 upsloping, 2 flat, 3 downsloping | |
| `num_major_vessels` | 0–3 | | Major vessels coloured by fluoroscopy |
| `thal` | text | `normal`, `fixed_defect`, `reversible_defect` | Thallium stress test result |
| `heart_disease_present` | 0/1 | | **Target.** 1 if any major vessel narrows by more than 50% |
| `site` | text | `cleveland`, `hungary`, `switzerland`, `va_long_beach` | Source hospital. Used for grouping, never as a feature. |
| `is_synthetic` | bool | | Only in the synthetic file |

The numeric ranges are sanity checks that catch impossible values. They are
not clinical limits.

## Feature sets

- **full13:** all 13 clinical features.
- **core10:** drops `num_major_vessels`, `thal` and `slope`, which are mostly
  missing outside Cleveland.

## UCI to project mapping

| UCI | Project | Conversion |
|---|---|---|
| `age`, `sex` | same | none |
| `cp` | `chest_pain_type` | none (1–4) |
| `trestbps` | `resting_blood_pressure` | 0 → missing |
| `chol` | `serum_cholesterol_mg_per_dl` | 0 → missing |
| `fbs` | `fasting_blood_sugar_gt_120_mg_per_dl` | none |
| `restecg` | `resting_ekg_results` | none |
| `thalach` | `max_heart_rate_achieved` | none |
| `exang` | `exercise_induced_angina` | none |
| `oldpeak` | `oldpeak_eq_st_depression` | none |
| `slope` | `slope_of_peak_exercise_st_segment` | none |
| `ca` | `num_major_vessels` | none |
| `thal` | `thal` | 3 → normal, 6 → fixed_defect, 7 → reversible_defect |
| `num` | `heart_disease_present` | 0 → 0, 1–4 → 1 |

Some Kaggle copies of this data re-encode `thal` as 1/2/3 and `cp` as 0–3.
The converter only accepts the original UCI codes and raises an error on
anything else, so a mismatched file can't be read silently.
