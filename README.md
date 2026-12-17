# Multi-Site Heart Disease Risk Prediction

Predicts heart disease risk from 10 routine clinical measurements. The model is
trained on 918 real patients from four hospitals, and every number reported
here comes from testing on a hospital the model never saw during training.

Research and portfolio project, not a diagnostic device.

![Heart Risk Check app](reports/figures/app_overview.png)

## The question

Most heart disease models are trained and tested on the 303-patient Cleveland
dataset and report about 0.90 AUC. I used all four UCI hospitals (Cleveland,
Hungary, Switzerland, VA Long Beach) and asked whether the model still works
at a hospital it hasn't seen.

| Evaluation | ROC-AUC (Logistic Regression, core10) |
|---|---:|
| Pooled 5×5 cross-validation | 0.888 |
| Held-out hospital: Hungary | 0.884 (95% CI 0.84–0.92) |
| Held-out hospital: Cleveland | 0.856 (0.81–0.90) |
| Held-out hospital: VA Long Beach | 0.731 (0.64–0.81) |
| Held-out hospital: Switzerland | 0.735 (0.51–0.95, only 8 healthy patients) |

![Held-out hospital AUC](reports/figures/site_validation_auc.png)

What came out of it ([full write-up](reports/SITE_VALIDATION.md)):
- Pooled CV overstates performance by up to about 0.15 AUC compared with a new hospital.
- A model trained only on Cleveland misses about half of the sick patients at
  hospitals that rarely recorded `thal`/`ca`. Imputing those values makes the
  patients look healthy. Dropping the three sparse features (core10) fixes most
  of it (sensitivity 0.77–0.85).
- Logistic Regression is as good as gradient boosting at this data size.

## Model v2

Tuned with Optuna inside nested leave-one-site-out evaluation, so the held-out
hospital never touches tuning, thresholds or model choice
([full write-up](reports/MODEL_V2.md)).

- Logistic Regression beat LightGBM on held-out hospitals (mean AUC 0.824 vs 0.816).
- SHAP caught a shortcut. "Test not recorded" flags were standing in for the
  hospital. Removing them kept AUC the same, and the model now depends on the
  patient instead of the site.
- Thresholds need local tuning. A threshold carried over from other hospitals
  caught only 79% of sick patients at Hungary. Setting the threshold and
  intercept on 40–90 local patients brings every site to 87–89% sensitivity
  and cuts Switzerland's calibration error from 0.30 to 0.04.
- At one shared threshold the model misses 26% of sick women versus 11% of
  sick men, even though AUC is the same for both.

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

- Imputation, scaling and encoding are fit inside the pipeline, on training
  folds only, so nothing leaks from the test data.
- The synthetic data generator is only for load-testing the app. The loader
  refuses it for training, both by source and by its `is_synthetic` column.
- Every cleaning step prints what it changed, and the raw files are
  checksummed in [docs/DATA.md](docs/DATA.md).
- Seeds are fixed, and each saved model records the library versions it was
  trained with.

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
