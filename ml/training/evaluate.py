"""Reusable evaluation: metrics, curves, confusion matrix, comparison chart.

All metrics handle undefined/degenerate cases safely (e.g. a confusion matrix
with an empty class, or a probability column that is constant). Plotting
functions use a non-interactive backend and save to disk; they never block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")  # non-interactive; safe for headless/script use
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    ConfusionMatrixDisplay,
)


@dataclass
class MetricSet:
    """Computed metrics for one model on one dataset."""

    accuracy: float
    precision: float
    recall: float          # sensitivity
    specificity: float
    f1: float
    roc_auc: float | None
    pr_auc: float | None
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict[str, object]:
        return {
            "accuracy": _round(self.accuracy),
            "precision": _round(self.precision),
            "recall_sensitivity": _round(self.recall),
            "specificity": _round(self.specificity),
            "f1": _round(self.f1),
            "roc_auc": _round(self.roc_auc),
            "pr_auc": _round(self.pr_auc),
            "confusion_matrix": {
                "tn": self.tn, "fp": self.fp, "fn": self.fn, "tp": self.tp,
            },
        }


def _round(v: float | None, n: int = 4) -> float | None:
    return None if v is None else round(float(v), n)


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator/denominator, or 0.0 when the denominator is 0."""
    return float(numerator) / float(denominator) if denominator else 0.0


def specificity_score(y_true, y_pred) -> float:
    """Specificity = TN / (TN + FP). Returns 0.0 if no actual negatives."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return _safe_divide(tn, tn + fp)


def compute_metrics(y_true, y_pred, y_prob=None) -> MetricSet:
    """Compute the full metric set. ROC/PR-AUC are None if probs unavailable
    or degenerate (single class present / constant probabilities)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    roc_auc: float | None = None
    pr_auc: float | None = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
            pr_auc = float(average_precision_score(y_true, y_prob))
        except ValueError:
            roc_auc = None
            pr_auc = None

    return MetricSet(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        specificity=_safe_divide(tn, tn + fp),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        tn=tn, fp=fp, fn=fn, tp=tp,
    )


# --------------------------------------------------------------------------- #
# Plotting (saved to disk)
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(y_true, y_pred, out_path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["No disease (0)", "Disease (1)"]
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_path)


def plot_roc_curve(y_true, y_prob, out_path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, out_path)


def plot_pr_curve(y_true, y_prob, out_path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, label=f"PR (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save(fig, out_path)


def plot_model_comparison(
    cv_means: dict[str, dict[str, float]], metric: str, out_path: Path
) -> None:
    """Bar chart comparing models on one CV metric."""
    names = list(cv_means)
    values = [cv_means[n].get(metric, 0.0) for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(names)), values)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric)
    ax.set_title(f"Model comparison — CV mean {metric}")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    fig.tight_layout()
    _save(fig, out_path)


def _save(fig, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
