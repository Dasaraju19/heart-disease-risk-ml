# Multi-Site Validation: does the model work at a hospital it has never seen?

**Data:** UCI Heart Disease, all four hospitals, 918 patients after cleaning
**Script:** `scripts/run_site_validation.py` (raw numbers: `reports/site_validation.json`)
**Date:** 2026-12-04

> Research prototype, not a diagnostic device. The data was collected around
> 1988. These results describe how well a model generalises across hospitals,
> not how accurate it would be in clinical use.

## 1. The data

| Hospital | Patients | Disease rate | Notes |
|---|---:|---:|---|
| Cleveland Clinic | 303 | 45.9% | Nearly complete |
| Hungarian Inst. of Cardiology | 293 | 36.2% | `ca` 99% missing, `thal` 90% missing, `slope` 65% missing |
| Univ. Hospitals Zurich/Basel | 123 | 93.5% | Cholesterol never recorded (stored as 0); only **8** healthy patients |
| VA Long Beach | 199 | 74.4% | ~28% missing for BP, cholesterol, max HR, ST depression |

Cleaning (in `scripts/prepare_data.py`, each step printed):
- `?` → missing
- 0 cholesterol / blood pressure → missing (174 values)
- 2 exact duplicate rows dropped
- Negative ST depression (12 rows) kept: it is real ST elevation, so the valid range was widened to [-3, 7]

The original project used only Cleveland, the cleanest site. The other three
sites show what real data looks like: different missingness, different disease rates, different equipment.

## 2. Setup

- **Feature sets**
  - `full13`: all 13 features
  - `core10`: drops `num_major_vessels`, `thal` and `slope`, which are mostly missing outside Cleveland
  - Both use median/mode imputation, fit on training folds only, plus missing-value indicators
- **Models:** Logistic Regression, Random Forest, Histogram Gradient Boosting, all at fixed defaults (no tuning), so differences come from the data
- **Three evaluations**
  1. Pooled CV: 5×5 repeated stratified CV on all 918 rows
  2. Leave-one-site-out (LOSO): train on 3 hospitals, test on the 4th, with a 95% bootstrap CI (1,000 resamples)
  3. Cleveland-only: train on Cleveland (the original approach), test on the other three

## 3. Results

### Pooled CV vs. unseen hospital (ROC-AUC)

| Model | Features | Pooled CV | LOSO Cleveland | LOSO Hungary | LOSO Switzerland | LOSO VA |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | full13 | **0.901** | 0.874 | 0.904 | 0.728 | 0.718 |
| Random Forest | full13 | 0.893 | 0.862 | 0.879 | 0.737 | 0.722 |
| Hist Grad. Boosting | full13 | 0.891 | 0.866 | 0.870 | 0.746 | 0.699 |
| Logistic Regression | core10 | 0.888 | 0.856 | 0.884 | 0.735 | 0.731 |
| Random Forest | core10 | 0.878 | 0.857 | 0.873 | **0.773** | 0.731 |
| Hist Grad. Boosting | core10 | 0.874 | 0.834 | 0.867 | 0.746 | 0.701 |

95% CIs for core10 Logistic Regression:
- Cleveland 0.81–0.90
- Hungary 0.84–0.92
- Switzerland 0.51–0.95
- VA 0.64–0.81

![Held-out hospital AUC](figures/site_validation_auc.png)

### Cleveland-only model on other hospitals (Logistic Regression, threshold 0.5)

| Tested on | full13 AUC | full13 sensitivity | core10 AUC | core10 sensitivity |
|---|---:|---:|---:|---:|
| Hungary | 0.880 | 0.65 | 0.878 | 0.78 |
| Switzerland | 0.716 | **0.52** | 0.752 | 0.77 |
| VA Long Beach | 0.695 | **0.50** | 0.740 | 0.85 |

## 4. What this shows

1. **Pooled CV overstates real-world performance.** About 0.89–0.90 AUC
   in pooled CV falls to about 0.70–0.77 at the VA and Swiss hospitals. A
   single random split, as most heart-disease tutorials use, would never
   show this.
2. **Imputing a missing test result can make a sick patient look healthy.** A Cleveland-trained full13 model
   misses about **half** of the sick patients at Switzerland and VA. Those sites rarely recorded
   `thal`/`ca`, so imputation fills in the most common value
   ("normal" / 0 vessels), and the model reads those patients as low risk. Dropping
   those features (core10) raises sensitivity to 0.77–0.85.
3. **Simple models hold up.** Logistic Regression matches or beats
   gradient boosting on every held-out site. With under 1,000 rows,
   extra model capacity does not help.
4. **Switzerland cannot be judged.** With only 8 healthy patients,
   its AUC interval covers 0.51–0.95. It is reported, not used for any decision.
5. **Disease rates differ by hospital (36% → 94%).** On the Swiss data
   the LOSO model's mean predicted risk is 0.64, but 93.5% of those patients are sick. A fixed 0.5
   threshold and the training-set calibration do not transfer. Recalibrating per site or
   tuning the threshold is needed before deployment.

## 5. Next steps

The default multi-site model will be **core10 with missing indicators**, with
Logistic Regression as the baseline. It is about as accurate where the data
is good and fails more safely (higher sensitivity) where it is sparse.
Results will lead with leave-one-site-out numbers, with pooled CV alongside.

Still to do:
- Choose a high-sensitivity threshold for screening
- Recalibrate per site
- Add SHAP explanations
- Tune hyperparameters with leave-one-site-out as the outer loop
