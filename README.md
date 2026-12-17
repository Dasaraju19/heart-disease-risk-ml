# Multi-Site Heart Disease Risk Prediction

An end-to-end machine-learning project that estimates heart disease risk from
13 clinical measurements. It is trained on real patients from four hospitals
and tested on a hospital the model never saw during training.

> Research and portfolio project. **Not a diagnostic device.**

## Why this project is different

Most heart-disease models train and test on the 303-patient Cleveland dataset
and report about 0.90 AUC. This project uses all **918 patients from 4
hospitals** (Cleveland, Hungary, Switzerland, VA Long Beach) and asks a
harder question: *does the model still work at a new hospital?*

| Evaluation | ROC-AUC (Logistic Regression, core10) |
|---|---:|
| Pooled 5×5 cross-validation | 0.888 |
| Held-out hospital: Hungary | 0.884 (95% CI 0.84–0.92) |
| Held-out hospital: Cleveland | 0.856 (0.81–0.90) |
| Held-out hospital: VA Long Beach | 0.731 (0.64–0.81) |
| Held-out hospital: Switzerland | 0.735 (0.51–0.95, only 8 healthy patients) |

![Held-out hospital AUC](reports/figures/site_validation_auc.png)

Key findings (full write-up: [reports/SITE_VALIDATION.md](reports/SITE_VALIDATION.md)):
- Pooled CV overstates performance by up to about 0.15 AUC compared with a new hospital.
- A model trained only on Cleveland **misses about half of the sick patients** at hospitals that rarely
  recorded `thal`/`ca`, because imputing them makes those patients look healthy. A
  10-feature model without them fixes most of this (sensitivity 0.77–0.85).
- Logistic Regression matches gradient boosting at this data size.

### Model v2 (full write-up: [reports/MODEL_V2.md](reports/MODEL_V2.md))

Tuned with Optuna inside nested leave-one-site-out evaluation, so the
held-out hospital never touches tuning, thresholds or model choice.

- **Logistic Regression beat LightGBM** on held-out hospitals (mean AUC 0.824 vs 0.816).
- **A shortcut was caught with SHAP.** "Test not recorded" flags were acting as a
  proxy for the hospital. Removing them kept AUC the same and made the model
  depend on the patient, not the site.
- **Thresholds and risk levels need local tuning.** A threshold carried over from other
  hospitals caught only 79% of sick patients at Hungary. A threshold and
  intercept set on about 40–90 local patients restore 87–89% sensitivity at every
  site, and cut Switzerland's calibration error from 0.30 to 0.04.
- **Fairness gap.** At a shared threshold the model misses 26% of sick women
  versus 11% of sick men, despite equal AUC.

![Why a patient scored high](reports/figures/shap_example_patient.png)

## Project structure

```
data/raw/          original UCI files for the four hospitals (CC BY 4.0)
data/processed/    cleaned CSVs built by scripts/prepare_data.py
ml/                config, loading, validation, preprocessing,
                   multi-site helpers (multisite.py) and SHAP (explain.py)
ml/training/       model registry, CV, tuning, nested CV, calibration, artifacts
ml/tests/          pytest suite
app/               prediction service, FastAPI API, Streamlit screen (+ tests)
scripts/           data prep and experiment scripts
reports/           results write-ups and figures
docs/              data notes and data dictionary
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt

python scripts/prepare_data.py          # raw UCI files -> data/processed/
python scripts/run_site_validation.py   # leave-one-hospital-out experiments
python scripts/evaluate_model_v2.py     # nested evaluation, thresholds, fairness
python scripts/train_model_v2.py        # final v2 model + SHAP -> models/heart_disease_v2
python -m ml.training.train             # Cleveland baseline model
python -m pytest ml/tests app/tests -q
```

## Run the app

The API and the Streamlit screen share one `Predictor` (`app/predictor.py`), so
they validate, fill missing values, apply thresholds and explain predictions
the same way. Both need a trained model (`python scripts/train_model_v2.py`).

```bash
uvicorn app.api:app --reload             # API at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py       # screen at http://localhost:8501
```

Or with Docker. The image trains the model from the committed data while it
builds, so no pickled model is stored in git:

```bash
docker compose up --build                # API on :8000, screen on :8501
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Risk, screening decision for the chosen hospital, filled-in values and a per-feature SHAP breakdown |
| `GET /model-info` | Model card as JSON: features, thresholds, held-out accuracy per hospital, limitations |
| `GET /health` | Service and model status |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"site": "new", "patient": {"age": 62, "sex": 1, "chest_pain_type": 4, "oldpeak_eq_st_depression": 2.4}}'
```

Only age, sex and chest pain type are required. Anything left out is treated
as not recorded and filled from the training data, and the response says
which values were filled. Out-of-range values are rejected with a 422.

GitHub Actions runs the tests on every push, then builds the Docker image and
calls the API inside it.

## How it's built

- **No leakage:** imputation, scaling and encoding are fit inside the pipeline
  on training folds only.
- **Synthetic data stays out of training:** the loader rejects it both by
  source and by the `is_synthetic` column. It's only for load-testing the app.
- **Cleaning is visible:** every cleaning step prints what it changed, and
  raw files are checksummed in [docs/DATA.md](docs/DATA.md).
- **Reproducible:** fixed seeds, and saved models record their dependency versions.

More detail: [Cleveland baseline](reports/CLEVELAND_BASELINE.md) ·
[multi-site validation](reports/SITE_VALIDATION.md) ·
[model v2](reports/MODEL_V2.md) ·
[data dictionary](docs/DATA_DICTIONARY.md)

## Roadmap

- [x] Four-hospital dataset and leave-one-site-out validation
- [x] Model v2: Optuna tuning, screening threshold, per-site calibration, SHAP, fairness by sex and age
- [x] FastAPI service, Streamlit app, Docker, GitHub Actions CI
- [ ] Cloud deployment, MLflow tracking
- [ ] Drift monitoring, prediction logging, model card
- [ ] Population-scale model on CDC BRFSS survey data (400k+ records)

## Data and attribution

UCI Heart Disease dataset (ID 45), CC BY 4.0. Contributors: Andras Janosi
(Hungarian Institute of Cardiology), William Steinbrunn and Matthias
Pfisterer (University Hospitals Zurich and Basel), Robert Detrano (V.A. Medical Center, Long Beach,
and Cleveland Clinic Foundation).
<https://archive.ics.uci.edu/dataset/45/heart+disease>
