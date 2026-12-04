"""Heart disease risk modelling on the UCI multi-hospital data.

- ``dataset_config``: paths, feature schema and UCI encoding rules
- ``data_loader``: loading by source, with synthetic data blocked from training
- ``data_validation``: schema and data-quality checks
- ``preprocessing``: leakage-safe sklearn preprocessing and UCI conversion
- ``training``: model registry, CV, tuning, calibration and artifacts
"""

from __future__ import annotations

__all__ = [
    "dataset_config",
    "data_loader",
    "data_validation",
    "preprocessing",
]

__version__ = "0.1.0"
