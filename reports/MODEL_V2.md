# Model v2: a multi-hospital model, evaluated honestly

**Model:** Logistic Regression on 10 clinical features, trained on all 918
patients from four hospitals.
**Scripts:**
- `scripts/evaluate_model_v2.py`: nested evaluation, thresholds, recalibration, fairness
- `scripts/train_model_v2.py`: final model and SHAP
- Raw numbers: `reports/model_v2_evaluation.json`, `reports/shap_summary.json`

> Research prototype, not a diagnostic device.

## 1. How it was evaluated

Every number below comes from **nested leave-one-site-out** evaluation. For
each hospital:

1. Hold the hospital out completely.
2. Tune both models with Optuna on the other three. Each trial is itself
   scored on hospitals left out of its training.
3. Pick the screening threshold (90% sensitivity) from out-of-site
   predictions on those three hospitals.
4. Fit, then score the held-out hospital once.

The held-out hospital never influences tuning, thresholds or model choice.
Switzerland has only 8 healthy patients, so its AUC is reported but excluded
from model choice. The rule was set before running: LightGBM had to beat
Logistic Regression by at least 0.01 mean AUC.

## 2. Model choice

| Held-out hospital | Logistic Regression | LightGBM |
|---|---:|---:|
| Cleveland | **0.864** (0.82–0.91) | 0.857 |
| Hungary | 0.857 (0.81–0.90) | **0.868** |
| VA Long Beach | **0.751** (0.67–0.83) | 0.722 |
| Switzerland (8 healthy) | 0.730 (0.51–0.94) | 0.757 |
| **Mean (excl. Switzerland)** | **0.824** | 0.816 |

LightGBM is not better, so the simpler, fully explainable model is used.
Final hyperparameters after tuning on all four sites: `C = 0.13`,
`class_weight = balanced`.

### Removing a shortcut

The first version used "was this test recorded?" indicators. SHAP showed
"cholesterol missing" and "blood sugar missing" among the model's largest
weights. Switzerland never recorded cholesterol and 94% of its patients are
sick, so the model was partly learning *which hospital* a patient came from.
Without the indicators, held-out AUC is unchanged (within ±0.005), cholesterol
falls from 4th to 7th in importance, and thresholds carry over between
hospitals much better. At VA, specificity at the carried-over threshold rose
from 0.06 to 0.33. The indicators are now off by default.

## 3. Screening threshold

![Threshold by site](figures/screening_threshold_by_site.png)

| Hospital | Carried-over threshold: sensitivity / specificity | Local threshold (30% sample): sensitivity / specificity |
|---|---|---|
| Cleveland | 0.86 / 0.68 | 0.87 / 0.63 |
| Hungary | **0.79** / 0.79 | 0.88 / 0.55 |
| Switzerland | 0.90 / 0.51 | 0.89 / 0.50 |
| VA Long Beach | 0.93 / 0.34 | 0.89 / 0.38 |

A threshold carried over from other hospitals mostly works. At Hungary, the
lowest-prevalence site, it catches only 79% of sick patients. Setting the
threshold on a local sample of about 40–90 patients brings every hospital to
0.87–0.89, close to the 0.90 target.

## 4. Calibration

![Recalibration](figures/recalibration_by_site.png)

| Hospital | Disease rate | Mean predicted, as trained | After local recalibration | Calibration error (ECE) before → after |
|---|---:|---:|---:|---:|
| Cleveland | 46% | 53% | 46% | 0.10 → 0.08 |
| Hungary | 36% | 47% | 36% | 0.22 → 0.18 |
| Switzerland | 93% | 63% | 94% | 0.30 → **0.04** |
| VA Long Beach | 74% | 70% | 74% | 0.11 → 0.07 |

`class_weight = balanced` pushes risk upward at the low-prevalence sites, and
Switzerland's very high disease rate is far from anything in training.
Refitting only the intercept on 30% of the site's patients fixes the average
risk everywhere. Switzerland's error drops from 0.30 to 0.04 using 37 patients.

## 5. Fairness

At each fold's carried-over threshold:

| Group | Patients | Disease rate | AUC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| Women | 193 | 26% | 0.78 | **0.74** | 0.83 |
| Men | 725 | 63% | 0.79 | 0.89 | 0.60 |
| Age < 45 | 178 | 33% | 0.81 | 0.76 | 0.89 |
| 45–54 | 293 | 47% | 0.81 | 0.83 | 0.73 |
| 55–64 | 344 | 69% | 0.77 | 0.90 | 0.49 |
| 65+ | 103 | 70% | 0.82 | 0.97 | 0.29 |

The model ranks women as well as men (AUC 0.78 vs 0.79). But with one shared
threshold it **misses 26% of sick women versus 11% of sick men**. Women here
have a much lower disease rate and fewer typical symptoms, so their risk
scores sit lower. Younger patients show the same pattern. A deployment would
need either group-aware thresholds (a clinical and ethical decision, not only
a technical one) or more data from women: only 193 of the 918 patients are
women, and just 6 at VA.

## 6. What drives predictions

![SHAP importance](figures/shap_importance.png)

The top drivers are chest pain type (asymptomatic chest pain raises risk
most), ST depression, sex, exercise-induced angina and max heart rate. These
match the cardiology literature for this cohort. Cholesterol and blood
pressure contribute little once the exercise-test results are known.

Every prediction comes with its own breakdown (`ml/explain.py`). The SHAP
values add up exactly to the model's log-odds.

![Example patient](figures/shap_example_patient.png)

## 7. What this means for deployment

1. Use the shipped model as-is only for ranking patients.
2. For screening at a new hospital, label a few dozen local patients first.
   Use them to refit the intercept and set a local threshold.
3. Report sensitivity separately for women. The default threshold under-serves them.
4. Every figure here comes from data collected around 1988, mostly from men
   referred for angiography.
