"""Cross-validation and hyperparameter tuning on the training set only.

Uses 5-fold StratifiedKFold and GridSearchCV with small grids. The test set
is never used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from .model_registry import ModelSpec, build_pipeline

RANDOM_STATE = 42
N_SPLITS = 5

# Metrics evaluated during cross-validation.
CV_SCORING = {
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "accuracy": "accuracy",
}


@dataclass
class CVResult:
    """Cross-validation summary (mean/std per metric) for one model."""

    key: str
    name: str
    means: dict[str, float]
    stds: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "name": self.name,
            "means": {k: round(v, 4) for k, v in self.means.items()},
            "stds": {k: round(v, 4) for k, v in self.stds.items()},
        }


@dataclass
class TuneResult:
    """GridSearchCV outcome for one model."""

    key: str
    name: str
    best_params: dict
    best_cv_score: float   # mean CV score of the refit metric (roc_auc)
    best_estimator: object
    scoring_metric: str


def _cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def cross_validate_model(
    spec: ModelSpec, x_train: pd.DataFrame, y_train: pd.Series
) -> CVResult:
    """Run stratified k-fold CV for a model's default pipeline."""
    pipeline = build_pipeline(spec)
    scores = cross_validate(
        pipeline, x_train, y_train,
        cv=_cv(), scoring=CV_SCORING, n_jobs=None, error_score="raise",
    )
    means = {m: float(np.mean(scores[f"test_{m}"])) for m in CV_SCORING}
    stds = {m: float(np.std(scores[f"test_{m}"])) for m in CV_SCORING}
    return CVResult(key=spec.key, name=spec.name, means=means, stds=stds)


def tune_model(
    spec: ModelSpec,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    scoring: str = "roc_auc",
) -> TuneResult:
    """Grid-search a model's hyperparameters on the training partition.

    Refits on the best ``scoring`` metric. If the grid is empty, fits defaults.
    """
    pipeline = build_pipeline(spec)
    if spec.param_grid:
        search = GridSearchCV(
            pipeline, param_grid=spec.param_grid,
            scoring=scoring, cv=_cv(), n_jobs=None, refit=True,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        return TuneResult(
            key=spec.key, name=spec.name,
            best_params=search.best_params_,
            best_cv_score=float(search.best_score_),
            best_estimator=search.best_estimator_,
            scoring_metric=scoring,
        )
    pipeline.fit(x_train, y_train)
    return TuneResult(
        key=spec.key, name=spec.name, best_params={},
        best_cv_score=float("nan"), best_estimator=pipeline,
        scoring_metric=scoring,
    )
