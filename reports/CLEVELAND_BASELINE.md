# Cleveland Baseline Model

The single-hospital baseline: trained and tested on the 303 Cleveland
patients, as most published work on this dataset does. The multi-hospital
results in [SITE_VALIDATION.md](SITE_VALIDATION.md) show how far this number
falls at other hospitals.

Reproduce with `python -m ml.training.train` and `python scripts/run_diagnostics.py`.

## Setup

- **Data:** `data/processed/cleveland.csv`, 303 patients, 45.9% with disease.
  There are 6 missing values (`ca` 4, `thal` 2), imputed inside the pipeline.
- **Split:** stratified 80/20 with seed 42. Train has 242 patients, test has 61.
  The test set was used once, at the end.
- **Models:** Logistic Regression, SVM (RBF), Random Forest, KNN, Gradient
  Boosting, Decision Tree. Each sits in a Pipeline with its own preprocessing.
  Only the linear, SVM and KNN models get scaling.
- **Selection:** 5-fold CV on the training set, ranked by
  `ROC-AUC mean − 0.5 × std`. The penalty favours models that are stable
  across folds, not only high on average.

## Cross-validation (training set)

| Model | ROC-AUC | Recall | Precision | Selection score |
|---|---|---|---|---:|
| **Logistic Regression** | **0.903 ± 0.014** | 0.78 | 0.88 | **0.895** |
| SVM (RBF) | 0.888 ± 0.024 | 0.77 | 0.82 | 0.876 |
| Random Forest | 0.888 ± 0.033 | 0.79 | 0.83 | 0.871 |
| KNN | 0.871 ± 0.039 | 0.78 | 0.82 | 0.852 |
| Gradient Boosting | 0.860 ± 0.016 | 0.78 | 0.78 | 0.852 |
| Decision Tree | 0.679 ± 0.059 | 0.69 | 0.64 | 0.649 |

Logistic Regression won and was tuned with a grid search. The best settings were
`C=0.1` and `class_weight='balanced'`, with a CV ROC-AUC of 0.903.

**Nested CV** checks whether choosing and tuning on the same data inflated
that score. It gave Logistic Regression 0.899 ± 0.011, only slightly lower,
and it stayed first. Next came SVM 0.895, Random Forest 0.891, KNN 0.887,
Gradient Boosting 0.874 and Decision Tree 0.796. The selection is not
overfitted.

## Test set (n = 61)

| Metric | Value |
|---|---:|
| ROC-AUC | 0.965 |
| Sensitivity | 0.93 |
| Specificity | 0.85 |
| Precision | 0.84 |
| Accuracy | 0.89 |

Confusion matrix: 26 true positives, 28 true negatives, 5 false positives,
2 missed cases.

The test AUC (0.965) is above the CV estimate (0.903). With 61 patients that
is ordinary variance, so the CV figure is the better estimate.

## Calibration

| Variant | Brier | Log loss |
|---|---:|---:|
| Uncalibrated | 0.127 | 0.407 |
| Sigmoid | 0.125 | 0.401 |
| Isotonic | 0.123 | 0.658 |

Logistic Regression is already close to calibrated. Sigmoid calibration barely
helps. Isotonic overfits 242 rows (log loss jumps), so the model is left
uncalibrated.

![Calibration](figures/calibration_curves.png)

## Takeaway

Within Cleveland the model looks strong: about 0.90 AUC with a simple, stable
linear model. That number only describes Cleveland. Tested on the other
three hospitals it drops to 0.70–0.88, and with missing `thal`/`ca` values it
misses about half of the sick patients. That gap is why the project moved to
multi-site validation.
