"""Nested cross-validation.

Model selection and tuning both use the training data, so the tuned CV score
of the winner is slightly optimistic. Nested CV tunes inside each outer fold
and scores on data the tuning never saw, giving an unbiased estimate of the
whole procedure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from .model_registry import ModelSpec, build_pipeline, get_model_specs

RANDOM_STATE = 42
OUTER_SPLITS = 5
# 3 inner folds keeps the cost down; this is a diagnostic, not the deployed model.
INNER_SPLITS = 3


@dataclass
class NestedCVResult:
    """Nested CV outcome for one model."""

    key: str
    name: str
    scoring: str
    outer_scores: list[float]

    @property
    def mean(self) -> float:
        return float(np.mean(self.outer_scores))

    @property
    def std(self) -> float:
        return float(np.std(self.outer_scores))

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "name": self.name,
            "scoring": self.scoring,
            "outer_scores": [round(s, 4) for s in self.outer_scores],
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
        }


def nested_cv_model(
    spec: ModelSpec,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    scoring: str = "roc_auc",
    outer_splits: int = OUTER_SPLITS,
    inner_splits: int = INNER_SPLITS,
) -> NestedCVResult:
    """Nested CV for one model's tune-and-score procedure.

    The inner GridSearchCV tunes within each outer training fold only; the
    outer fold's test data is used purely for scoring.
    """
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=RANDOM_STATE)
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=RANDOM_STATE)

    pipeline = build_pipeline(spec)
    if spec.param_grid:
        estimator = GridSearchCV(
            pipeline, param_grid=spec.param_grid, scoring=scoring,
            cv=inner, refit=True, error_score="raise", n_jobs=-1,
        )
    else:
        estimator = pipeline

    # cross_val_score re-fits `estimator` (incl. its inner search) on each outer
    # training fold and scores on the untouched outer test fold.
    outer_scores = cross_val_score(
        estimator, x, y, cv=outer, scoring=scoring, error_score="raise",
    )
    return NestedCVResult(
        key=spec.key, name=spec.name, scoring=scoring,
        outer_scores=[float(s) for s in outer_scores],
    )


def nested_cv_all(
    x: pd.DataFrame,
    y: pd.Series,
    specs: dict[str, ModelSpec] | None = None,
    *,
    scoring: str = "roc_auc",
) -> dict[str, NestedCVResult]:
    """Run nested CV for every registered model."""
    specs = specs or get_model_specs()
    return {k: nested_cv_model(s, x, y, scoring=scoring) for k, s in specs.items()}
