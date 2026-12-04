"""Multi-site validation on the 4-hospital UCI Heart Disease data.

Answers one question: does a model trained at some hospitals still work at a
hospital it has never seen?

Experiments
-----------
1. Pooled 5x stratified CV on all 918 records (the "optimistic" number most
   tutorials report).
2. Leave-one-site-out (LOSO): train on 3 hospitals, test on the 4th. Each
   held-out AUC gets a 95% bootstrap confidence interval.
3. Single-site baseline: train on Cleveland only (what the original project
   did) and test on each of the other three hospitals.

Each is run for two feature sets:
- ``full13``: all 13 features, median/mode imputation + missing indicators.
- ``core10``: drops ``num_major_vessels``, ``thal`` and ``slope`` (mostly
  missing outside Cleveland), + missing indicators.

Models use fixed, sensible defaults (no tuning) so the comparison is about
data and generalisation, not hyperparameter luck.

Outputs: reports/site_validation.json, reports/figures/site_validation_auc.png

Run:
    python scripts/run_site_validation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import data_loader as dl  # noqa: E402
from ml import dataset_config as cfg  # noqa: E402
from ml import preprocessing as pp  # noqa: E402
from ml.training.evaluate import compute_metrics  # noqa: E402

RANDOM_STATE = 42
N_BOOT = 1000
REPORTS = cfg.PROJECT_ROOT / "reports"
FIG_PATH = REPORTS / "figures" / "site_validation_auc.png"
JSON_PATH = REPORTS / "site_validation.json"

FEATURE_SETS = {
    "full13": (cfg.NUMERIC_FEATURES, cfg.CATEGORICAL_FEATURES),
    "core10": (cfg.CORE_NUMERIC_FEATURES, cfg.CORE_CATEGORICAL_FEATURES),
}

MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE), True),
    "Random Forest": (
        RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                               random_state=RANDOM_STATE, n_jobs=-1), False),
    "Hist Gradient Boosting": (
        HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                       max_iter=200, random_state=RANDOM_STATE), False),
}


def make_pipeline(model_name: str, feature_set: str) -> Pipeline:
    estimator, scale = MODELS[model_name]
    num, cat = FEATURE_SETS[feature_set]
    pre = pp.build_preprocessor(
        scale_numeric=scale, numeric_features=num, categorical_features=cat,
        add_missing_indicator=True,
    )
    return Pipeline([("preprocessor", pre), ("classifier", clone(estimator))])


def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, seed: int = RANDOM_STATE):
    """95% percentile bootstrap CI for ROC-AUC (resamples with both classes)."""
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def evaluate_holdout(pipe: Pipeline, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    x_tr, y_tr = dl.split_features_target(train)
    x_te, y_te = dl.split_features_target(test)
    pipe.fit(x_tr, y_tr)
    prob = pipe.predict_proba(x_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    m = compute_metrics(y_te, pred, prob).to_dict()
    m["roc_auc_ci95"] = bootstrap_auc_ci(y_te.to_numpy(), prob)
    m["brier"] = round(float(brier_score_loss(y_te, prob)), 4)
    m["n_test"] = int(len(y_te))
    m["n_test_negative"] = int((y_te == 0).sum())
    m["test_positive_rate"] = round(float(y_te.mean()), 4)
    m["mean_predicted_risk"] = round(float(prob.mean()), 4)
    return m


def main() -> None:
    df = dl.load_for_clinical_training("uci_multisite")
    sites = list(cfg.UCI_SITES)
    results: dict = {"n_records": len(df), "sites": {}, "pooled_cv": {},
                     "leave_one_site_out": {}, "cleveland_only": {}}
    for s in sites:
        sub = df[df[cfg.SITE] == s]
        results["sites"][s] = {"n": len(sub),
                               "positive_rate": round(float(sub[cfg.TARGET].mean()), 4)}

    x_all, y_all = dl.split_features_target(df)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)

    for fs in FEATURE_SETS:
        results["pooled_cv"][fs] = {}
        results["leave_one_site_out"][fs] = {}
        results["cleveland_only"][fs] = {}
        for model in MODELS:
            scores = cross_val_score(make_pipeline(model, fs), x_all, y_all,
                                     cv=cv, scoring="roc_auc", n_jobs=-1)
            results["pooled_cv"][fs][model] = {
                "roc_auc_mean": round(float(scores.mean()), 4),
                "roc_auc_std": round(float(scores.std()), 4),
            }

            loso = {}
            for held in sites:
                loso[held] = evaluate_holdout(
                    make_pipeline(model, fs),
                    df[df[cfg.SITE] != held], df[df[cfg.SITE] == held])
            results["leave_one_site_out"][fs][model] = loso

            clev = {}
            train = df[df[cfg.SITE] == "cleveland"]
            for held in sites[1:]:
                clev[held] = evaluate_holdout(
                    make_pipeline(model, fs), train, df[df[cfg.SITE] == held])
            results["cleveland_only"][fs][model] = clev

            print(f"[{fs}] {model}: pooled AUC "
                  f"{results['pooled_cv'][fs][model]['roc_auc_mean']:.3f} | LOSO "
                  + "  ".join(f"{s}={loso[s]['roc_auc']:.3f}" for s in sites))

    JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWritten: {JSON_PATH}")
    plot_loso(results, "core10")
    print(f"Written: {FIG_PATH}")


def plot_loso(results: dict, feature_set: str) -> None:
    """Dot + 95% CI per model for each held-out hospital.

    Points (not bars) because AUC has no meaningful zero; 0.5 = chance.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, validated
    markers = ["o", "s", "D"]                    # secondary encoding
    text, muted, grid = "#262626", "#6b6b6b", "#e5e5e5"
    sites = list(cfg.UCI_SITES)
    names = ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"]
    loso = results["leave_one_site_out"][feature_set]
    models = list(loso)
    first = loso[models[0]]
    labels = [f"{nm}\nn={first[s]['n_test']}, {first[s]['n_test_negative']} healthy"
              for nm, s in zip(names, sites)]
    x = np.arange(len(sites))

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.axhline(0.5, color=muted, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(sites) - 0.5, 0.505, "chance", color=muted, fontsize=8,
            ha="right", va="bottom")
    for i, (model, color, mk) in enumerate(zip(models, colors, markers)):
        res = loso[model]
        aucs = np.array([res[s]["roc_auc"] for s in sites])
        lo = aucs - np.array([res[s]["roc_auc_ci95"][0] for s in sites])
        hi = np.array([res[s]["roc_auc_ci95"][1] for s in sites]) - aucs
        pos = x + (i - 1) * 0.18
        ax.errorbar(pos, aucs, yerr=[lo, hi], fmt="none", ecolor=color,
                    elinewidth=2, capsize=0)
        ax.scatter(pos, aucs, s=60, color=color, marker=mk, label=model,
                   edgecolors="white", linewidths=2, zorder=3)

    ax.set_xticks(x, labels, color=text, fontsize=9)
    ax.set_xlim(-0.5, len(sites) - 0.5)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("ROC-AUC on held-out hospital", color=text)
    fig.suptitle("Train on 3 hospitals, test on the 4th (core10 features, 95% bootstrap CI)",
                 color=text, x=0.01, ha="left", fontsize=11)
    ax.yaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=text, length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=3, fontsize=9, handletextpad=0.3)
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_loso(json.loads(JSON_PATH.read_text(encoding="utf-8")), "core10")
    else:
        main()
