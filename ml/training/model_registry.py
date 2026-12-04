"""Supported model definitions, preprocessing strategy, and tuning grids.

Each entry pairs an estimator with:
- whether numeric features need scaling (scale-sensitive vs tree-based),
- a modest hyperparameter grid (kept small for a 303-record dataset),

and builds a full leakage-safe ``Pipeline`` (preprocessor + classifier) on
demand via :func:`build_pipeline`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .. import preprocessing as pp

RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelSpec:
    """Definition of one candidate model."""

    key: str
    name: str
    estimator: BaseEstimator
    scale_numeric: bool
    # Grid keys are prefixed with 'classifier__' to target the pipeline step.
    param_grid: dict[str, list[Any]] = field(default_factory=dict)


def get_model_specs() -> dict[str, ModelSpec]:
    """Return the registry of the six candidate models.

    ``class_weight='balanced'`` is included in the search space (not forced)
    for models that support it, so tuning can decide whether it helps.
    """
    return {
        "logistic_regression": ModelSpec(
            key="logistic_regression",
            name="Logistic Regression",
            estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            scale_numeric=True,
            param_grid={
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "random_forest": ModelSpec(
            key="random_forest",
            name="Random Forest",
            estimator=RandomForestClassifier(random_state=RANDOM_STATE),
            scale_numeric=False,
            param_grid={
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 4, 6],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "svm": ModelSpec(
            key="svm",
            name="SVM (RBF)",
            # Wrap SVC in CalibratedClassifierCV to expose calibrated
            # predict_proba without the deprecated SVC(probability=True).
            estimator=CalibratedClassifierCV(
                SVC(kernel="rbf", random_state=RANDOM_STATE),
                ensemble=False,
            ),
            scale_numeric=True,
            param_grid={
                "classifier__estimator__C": [0.1, 1.0, 10.0],
                "classifier__estimator__gamma": ["scale", "auto"],
                "classifier__estimator__class_weight": [None, "balanced"],
            },
        ),
        "knn": ModelSpec(
            key="knn",
            name="K-Nearest Neighbors",
            estimator=KNeighborsClassifier(),
            scale_numeric=True,
            param_grid={
                "classifier__n_neighbors": [3, 5, 7, 9, 11],
                "classifier__weights": ["uniform", "distance"],
            },
        ),
        "decision_tree": ModelSpec(
            key="decision_tree",
            name="Decision Tree",
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            scale_numeric=False,
            param_grid={
                "classifier__max_depth": [3, 4, 5, 6, None],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "gradient_boosting": ModelSpec(
            key="gradient_boosting",
            name="Gradient Boosting",
            estimator=GradientBoostingClassifier(random_state=RANDOM_STATE),
            scale_numeric=False,
            param_grid={
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        ),
    }


def build_pipeline(spec: ModelSpec) -> Pipeline:
    """Build an unfitted pipeline: preprocessor + classifier.

    The preprocessor is created fresh so scaling matches the model's needs and
    no state is shared across models.
    """
    pre = pp.build_preprocessor(scale_numeric=spec.scale_numeric)
    return Pipeline(steps=[("preprocessor", pre), ("classifier", spec.estimator)])
