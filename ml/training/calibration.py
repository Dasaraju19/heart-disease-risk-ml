"""Probability calibration checks on training data.

Out-of-fold probabilities from ``cross_val_predict`` are scored with the Brier
score, log loss and a calibration curve, and compared against sigmoid and
isotonic ``CalibratedClassifierCV``. The test set is not used.

Predicted probabilities are model outputs, not clinical risk percentages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV, calibration_curve  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

RANDOM_STATE = 42
N_SPLITS = 5


@dataclass
class CalibrationMetrics:
    """Calibration metrics for one probability set."""

    label: str
    brier: float
    log_loss: float
    curve_prob_true: list[float]
    curve_prob_pred: list[float]

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "brier_score": round(self.brier, 4),
            "log_loss": round(self.log_loss, 4),
            "calibration_curve": {
                "prob_true": [round(v, 4) for v in self.curve_prob_true],
                "prob_pred": [round(v, 4) for v in self.curve_prob_pred],
            },
        }


def _cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def cv_probabilities(estimator, x: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Out-of-fold positive-class probabilities on the training data.

    Uses cross_val_predict so each row is scored by a fold-model that did not
    train on it (no leakage, no test-set use).
    """
    proba = cross_val_predict(
        clone(estimator), x, y, cv=_cv(), method="predict_proba"
    )
    return proba[:, 1]


def evaluate_calibration(
    y_true, y_prob, *, label: str, n_bins: int = 10
) -> CalibrationMetrics:
    """Compute Brier score, log loss, and a binned calibration curve.

    Log loss clips probabilities internally (sklearn) so 0/1 extremes are safe.
    The number of effective bins may be < ``n_bins`` on small data.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, y_prob, labels=[0, 1]))
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    return CalibrationMetrics(
        label=label,
        brier=brier,
        log_loss=ll,
        curve_prob_true=[float(v) for v in prob_true],
        curve_prob_pred=[float(v) for v in prob_pred],
    )


def compare_calibration(
    base_estimator, x: pd.DataFrame, y: pd.Series
) -> dict[str, CalibrationMetrics]:
    """Compare uncalibrated vs CV-calibrated (sigmoid, isotonic) probabilities.

    All probabilities are obtained via CV on the training data only. The
    calibrated variants wrap the base estimator in CalibratedClassifierCV, which
    fits calibration on inner folds — so this remains leakage-safe when scored
    through cross_val_predict.
    """
    results: dict[str, CalibrationMetrics] = {}

    # Uncalibrated base model.
    base_prob = cv_probabilities(base_estimator, x, y)
    results["uncalibrated"] = evaluate_calibration(y, base_prob, label="uncalibrated")

    # Calibrated variants (sigmoid/Platt and isotonic).
    for method in ("sigmoid", "isotonic"):
        calibrated = CalibratedClassifierCV(
            clone(base_estimator), method=method, cv=_cv(),
        )
        prob = cv_probabilities(calibrated, x, y)
        results[method] = evaluate_calibration(y, prob, label=method)

    return results


def plot_calibration_curves(
    results: dict[str, CalibrationMetrics], out_path: Path, title: str
) -> None:
    """Overlay calibration curves for each probability set."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfectly calibrated")
    for label, m in results.items():
        ax.plot(m.curve_prob_pred, m.curve_prob_true, marker="o",
                label=f"{label} (Brier={m.brier:.3f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
