"""Per-patient explanations with SHAP, reported per original clinical feature.

The pipeline turns 10 clinical inputs into ~25 model columns (one-hot levels
and "was missing" indicators). SHAP values for those columns are summed back
to the input they came from, so an explanation reads "chest pain type raised
the risk" rather than "cat__chest_pain_type_4.0 raised the log-odds".

Values are in log-odds: positive raises the predicted risk, negative lowers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from . import dataset_config as cfg


def source_feature(column: str, features: list[str]) -> str:
    """Map a transformed column name back to the input feature it came from."""
    name = column.split("__", 1)[-1].removeprefix("missingindicator_")
    for feat in sorted(features, key=len, reverse=True):
        if name == feat or name.startswith(feat + "_"):
            return feat
    raise KeyError(f"Cannot map column '{column}' to an input feature")


def _plain(v):
    """numpy scalar -> plain Python value (JSON-friendly)."""
    return v.item() if hasattr(v, "item") else v


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)


class PipelineExplainer:
    """SHAP explainer for a fitted ``preprocessor -> classifier`` pipeline."""

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame):
        self.pre = pipeline.named_steps["preprocessor"]
        self.clf = pipeline.named_steps["classifier"]
        self.features = [c for c in cfg.FEATURE_ORDER if c in self._used_inputs()]
        columns = list(self.pre.get_feature_names_out())
        self.sources = [source_feature(c, self.features) for c in columns]
        self.explainer = shap.Explainer(self.clf, _dense(self.pre.transform(background)))

    def _used_inputs(self) -> set[str]:
        used: set[str] = set()
        for name, _, cols in self.pre.transformers_:
            if name != "remainder" and isinstance(cols, list):
                used.update(cols)
        return used

    @property
    def base_value(self) -> float:
        """Average log-odds over the background data."""
        return float(np.ravel(self.explainer.expected_value)[-1])

    def contributions(self, x: pd.DataFrame) -> pd.DataFrame:
        """One row per patient, one column per input feature (log-odds)."""
        values = self.explainer(_dense(self.pre.transform(x))).values
        if values.ndim == 3:  # some explainers return one slice per class
            values = values[..., 1]
        per_column = pd.DataFrame(values, index=x.index, columns=self.sources)
        return per_column.T.groupby(level=0).sum().T[self.features]

    def explain_one(self, row: pd.DataFrame, top: int = 5) -> list[dict]:
        """Largest contributions for a single patient, biggest first."""
        contrib = self.contributions(row).iloc[0]
        order = contrib.abs().sort_values(ascending=False).index[:top]
        return [
            {
                "feature": f,
                "value": None if pd.isna(row.iloc[0][f]) else _plain(row.iloc[0][f]),
                "contribution": round(float(contrib[f]), 4),
                "direction": "raises risk" if contrib[f] > 0 else "lowers risk",
            }
            for f in order
        ]
