"""Building blocks for models that have to work across hospitals.

- pipelines for the candidate models on a chosen feature set
- leave-one-site-out (LOSO) splits and out-of-fold predictions
- Optuna tuning scored on held-out hospitals
- screening thresholds, recalibration and calibration error
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from . import data_loader as dl
from . import dataset_config as cfg
from . import preprocessing as pp

RANDOM_STATE = 42

FEATURE_SETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "full13": (cfg.NUMERIC_FEATURES, cfg.CATEGORICAL_FEATURES),
    "core10": (cfg.CORE_NUMERIC_FEATURES, cfg.CORE_CATEGORICAL_FEATURES),
}

MODEL_NAMES = {"logreg": "Logistic Regression", "lightgbm": "LightGBM"}

# A held-out site needs this many patients in each class before its AUC is
# used for tuning or model choice. Switzerland (8 healthy) falls below it.
MIN_PER_CLASS = 15


def make_pipeline(model: str, params: dict | None = None,
                  feature_set: str = "core10",
                  missing_indicators: bool = False) -> Pipeline:
    """Preprocessing + classifier.

    Missing-value indicators are off by default: in this data, whether a test
    was recorded mostly reflects the hospital, and the model used them as a
    shortcut to the site's disease rate (held-out AUC was lower with them).
    """
    params = dict(params or {})
    num, cat = FEATURE_SETS[feature_set]
    if model == "logreg":
        est = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **params)
        scale = True
    elif model == "lightgbm":
        est = LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=1, **params)
        scale = False
    else:
        raise ValueError(f"Unknown model '{model}'")
    pre = pp.build_preprocessor(
        scale_numeric=scale, numeric_features=num, categorical_features=cat,
        add_missing_indicator=missing_indicators,
    )
    return Pipeline([("preprocessor", pre), ("classifier", est)])


def suggest_params(trial: optuna.Trial, model: str) -> dict:
    if model == "logreg":
        return {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 31),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def loso_splits(df: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield (held-out site, train frame, test frame) for each site."""
    for site in df[cfg.SITE].unique():
        mask = df[cfg.SITE] == site
        yield site, df[~mask], df[mask]


def is_reliable(y: pd.Series | np.ndarray) -> bool:
    y = np.asarray(y)
    return bool(min((y == 0).sum(), (y == 1).sum()) >= MIN_PER_CLASS)


def loso_oof(factory: Callable[[], Pipeline], df: pd.DataFrame) -> pd.Series:
    """Out-of-site probability for every row: each site scored by a model
    trained on the other sites."""
    oof = pd.Series(np.nan, index=df.index, dtype=float)
    for _, train, test in loso_splits(df):
        x_tr, y_tr = dl.split_features_target(train)
        x_te, _ = dl.split_features_target(test)
        pipe = factory().fit(x_tr, y_tr)
        oof.loc[test.index] = pipe.predict_proba(x_te)[:, 1]
    return oof


def mean_site_auc(df: pd.DataFrame, prob: pd.Series) -> float:
    """Average AUC over sites with enough patients in both classes."""
    aucs = [
        roc_auc_score(g[cfg.TARGET], prob.loc[g.index])
        for _, g in df.groupby(cfg.SITE)
        if is_reliable(g[cfg.TARGET])
    ]
    return float(np.mean(aucs))


def tune(model: str, df: pd.DataFrame, n_trials: int, seed: int = RANDOM_STATE) -> dict:
    """Optuna search maximising mean held-out-site AUC (LOSO within ``df``)."""
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model)
        oof = loso_oof(lambda: make_pipeline(model, params), df)
        return mean_site_auc(df, oof)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    if model == "lightgbm":
        best["subsample_freq"] = 1
    return {"params": best, "score": float(study.best_value)}


def threshold_for_sensitivity(y, prob, target: float = 0.90) -> float:
    """Highest threshold whose sensitivity is at least ``target``."""
    y = np.asarray(y)
    prob = np.asarray(prob)
    pos = np.sort(prob[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def sens_spec(y, pred) -> tuple[float, float]:
    y = np.asarray(y)
    pred = np.asarray(pred)
    sens = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    spec = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    return sens, spec


def bootstrap_auc_ci(y, prob, n_boot: int = 1000, seed: int = RANDOM_STATE):
    """95% percentile bootstrap interval for ROC-AUC."""
    y = np.asarray(y)
    prob = np.asarray(prob)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def expected_calibration_error(y, prob, n_bins: int = 10) -> float:
    y = np.asarray(y)
    prob = np.asarray(prob)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(ece)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def recalibrate_intercept(y_local, prob_local, prob_new) -> np.ndarray:
    """Shift predictions so their mean matches a local sample's disease rate.

    Only the intercept is refitted (calibration-in-the-large). One parameter
    is all a sample of a few dozen patients can support.
    """
    y_local = np.asarray(y_local, dtype=float)
    z_local = _logit(prob_local)
    shift = 0.0
    for _ in range(50):  # Newton steps for the intercept-only logistic fit
        p = 1 / (1 + np.exp(-(z_local + shift)))
        grad = (y_local - p).sum()
        hess = (p * (1 - p)).sum()
        if hess < 1e-9:
            break
        step = grad / hess
        shift += step
        if abs(step) < 1e-8:
            break
    return 1 / (1 + np.exp(-(_logit(prob_new) + shift)))


AGE_BINS = [0, 45, 55, 65, 200]
AGE_LABELS = ["<45", "45-54", "55-64", "65+"]


def age_group(age: pd.Series) -> pd.Series:
    return pd.cut(age, AGE_BINS, right=False, labels=AGE_LABELS)
