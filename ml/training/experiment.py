"""Experiment orchestration: CV comparison and model selection logic.

Selection is driven by cross-validation (never the test set). The ranking is a
deliberate, documented policy for a medical-screening context, not a single
metric:

Primary:  ROC-AUC mean (discrimination), with a penalty for instability (std).
Context:  recall (sensitivity) matters because false negatives are the most
          dangerous error; specificity/precision inform the trade-off.

The chosen score is: ``roc_auc_mean - 0.5 * roc_auc_std`` (stability-adjusted
AUC). Ties and close calls are reported so a human can apply judgement.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .model_registry import ModelSpec, get_model_specs
from .tune import CVResult, cross_validate_model


@dataclass
class ComparisonOutcome:
    """Result of comparing all models by cross-validation."""

    cv_results: dict[str, CVResult]
    ranked: list[tuple[str, float]]  # (key, stability_adjusted_auc), best first
    selected_key: str

    def selection_score(self, key: str) -> float:
        cv = self.cv_results[key]
        return cv.means["roc_auc"] - 0.5 * cv.stds["roc_auc"]


def compare_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    specs: dict[str, ModelSpec] | None = None,
) -> ComparisonOutcome:
    """Cross-validate every model and rank by stability-adjusted ROC-AUC."""
    specs = specs or get_model_specs()
    cv_results: dict[str, CVResult] = {}
    for key, spec in specs.items():
        cv_results[key] = cross_validate_model(spec, x_train, y_train)

    def score(key: str) -> float:
        cv = cv_results[key]
        return cv.means["roc_auc"] - 0.5 * cv.stds["roc_auc"]

    ranked = sorted(
        ((k, score(k)) for k in cv_results), key=lambda t: t[1], reverse=True
    )
    selected_key = ranked[0][0]
    return ComparisonOutcome(
        cv_results=cv_results, ranked=ranked, selected_key=selected_key
    )


def comparison_table(outcome: ComparisonOutcome) -> pd.DataFrame:
    """Build a readable comparison DataFrame (CV means ± stds)."""
    rows = []
    for key, cv in outcome.cv_results.items():
        row = {"model": cv.name, "key": key}
        for metric in cv.means:
            row[f"{metric}_mean"] = round(cv.means[metric], 4)
            row[f"{metric}_std"] = round(cv.stds[metric], 4)
        row["selection_score"] = round(outcome.selection_score(key), 4)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("selection_score", ascending=False)
    return df.reset_index(drop=True)
