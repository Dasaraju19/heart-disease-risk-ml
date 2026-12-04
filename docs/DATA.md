# Data

## Source

All real data comes from the **UCI Heart Disease dataset** (ID 45), licensed
CC BY 4.0: <https://archive.ics.uci.edu/dataset/45/heart+disease>

The four hospital files sit in `data/raw/` exactly as downloaded:

| File | Hospital | Patients | SHA-256 (first 16) |
|---|---|---:|---|
| `processed.cleveland.data` | Cleveland Clinic Foundation | 303 | `a74b7efa387bc9d1` |
| `processed.hungarian.data` | Hungarian Institute of Cardiology, Budapest | 294 | `d1ad108f785768cd` |
| `processed.switzerland.data` | University Hospitals Zurich and Basel | 123 | `834a405ccf5b66ab` |
| `processed.va.data` | V.A. Medical Center, Long Beach | 200 | `e7c93d8d0d2acdad` |

Data was collected around 1988.

## Processed files

`python scripts/prepare_data.py` builds:

| File | Rows | Contents |
|---|---:|---|
| `data/processed/uci_multisite.csv` | 918 | All four hospitals plus a `site` column |
| `data/processed/cleveland.csv` | 303 | Cleveland only, used by the baseline model |

`uci_multisite.csv` already includes the Cleveland patients, so never stack
the two files.

### Cleaning steps

1. `?` becomes missing.
2. A 0 for cholesterol or resting blood pressure becomes missing (174
   values). Outside Cleveland, 0 is a placeholder; every Swiss cholesterol
   value is 0.
3. Two exact duplicate rows (one in Hungary, one in VA) are dropped, so the
   same patient can't appear in both a training and a test fold.
4. UCI names and codes are converted to the project schema (see the
   [data dictionary](DATA_DICTIONARY.md)).

Negative ST depression values (12 rows, Switzerland and VA) are kept. They
are real ST elevation, not errors.

### What differs between hospitals

| Hospital | Disease rate | Mostly missing |
|---|---:|---|
| Cleveland | 45.9% | nothing significant |
| Hungary | 36.2% | `num_major_vessels` 99%, `thal` 90%, `slope` 65% |
| Switzerland | 93.5% | cholesterol 100%, `num_major_vessels` 96%, fasting blood sugar 61% |
| VA Long Beach | 74.4% | `num_major_vessels` 99%, `thal` 83%, ~28% of BP/cholesterol/HR/ST |

These differences are why the project evaluates on held-out hospitals.
Results are in [reports/SITE_VALIDATION.md](../reports/SITE_VALIDATION.md).

## Synthetic data

`python scripts/generate_synthetic_data.py` writes 50,000 synthetic rows to
`data/synthetic/heart_synthetic.csv` (not committed). They exist to load-test
the pipeline, API and app. Every row has `is_synthetic = True`, and
`ml.data_loader.load_for_clinical_training` refuses synthetic data, so it
can't end up in a trained model by accident.

## Limitations

- Fewer than 1,000 patients, collected around 1988 at four hospitals.
- The patients are mostly male and selected for angiography. They are not a
  general population.
- Missing data is heavy outside Cleveland and is not missing at random.
- Not validated for clinical use.
