"""Reproducible, stratified train/test splitting.

The final test set is reserved here and must not be used for model selection or
hyperparameter tuning. All CV/tuning happens on the training partition only.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .. import dataset_config as cfg

RANDOM_STATE = 42
TEST_SIZE = 0.20


@dataclass(frozen=True)
class SplitResult:
    """Container for a stratified split and its configuration."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    random_state: int
    test_size: float

    def summary(self) -> dict[str, object]:
        """Return a JSON-serializable summary of the split."""
        return {
            "random_state": self.random_state,
            "test_size": self.test_size,
            "n_train": int(len(self.y_train)),
            "n_test": int(len(self.y_test)),
            "train_class_counts": {
                int(k): int(v)
                for k, v in self.y_train.value_counts().sort_index().items()
            },
            "test_class_counts": {
                int(k): int(v)
                for k, v in self.y_test.value_counts().sort_index().items()
            },
        }


def stratified_split(
    x: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> SplitResult:
    """Stratified train/test split preserving class proportions.

    Raises ``ValueError`` if the target has fewer than two classes (stratify
    would be meaningless).
    """
    if y.nunique() < 2:
        raise ValueError("Target must have at least two classes to stratify.")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return SplitResult(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        random_state=random_state,
        test_size=test_size,
    )
