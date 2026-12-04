"""Train and save the multi-site model (v2) used by the API and app.

Uses the model chosen by ``scripts/evaluate_model_v2.py`` (run that first):
1. Tune it with Optuna on all four hospitals (leave-one-site-out scoring).
2. Set screening thresholds (sensitivity >= 90%) from out-of-site
   predictions: one per known hospital, plus a pooled default.
3. Fit on all 918 patients.
4. Compute SHAP importance and save a worked example.
5. Save everything to models/heart_disease_v2/.

Run:
    python scripts/train_model_v2.py [--force]
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import data_loader as dl  # noqa: E402
from ml import dataset_config as cfg  # noqa: E402
from ml import multisite as ms  # noqa: E402
from ml.explain import PipelineExplainer  # noqa: E402
from ml.training import artifacts  # noqa: E402

VERSION = "v2"
FEATURE_SET = "core10"
N_TRIALS = 40
TARGET_SENSITIVITY = 0.90
N_BACKGROUND = 100

REPORTS = cfg.PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
EVALUATION = REPORTS / "model_v2_evaluation.json"

LABELS = {
    "age": "Age",
    "sex": "Sex",
    "chest_pain_type": "Chest pain type",
    "resting_blood_pressure": "Resting blood pressure",
    "serum_cholesterol_mg_per_dl": "Cholesterol",
    "fasting_blood_sugar_gt_120_mg_per_dl": "Fasting blood sugar > 120",
    "resting_ekg_results": "Resting ECG",
    "max_heart_rate_achieved": "Max heart rate",
    "exercise_induced_angina": "Exercise-induced angina",
    "oldpeak_eq_st_depression": "ST depression",
}


def main(force: bool) -> None:
    if not EVALUATION.exists():
        raise SystemExit("Run scripts/evaluate_model_v2.py first.")
    evaluation = json.loads(EVALUATION.read_text(encoding="utf-8"))
    model = evaluation["chosen_model"]

    paths = artifacts.resolve_paths(VERSION)
    if paths.version_dir.exists():
        if not force:
            raise SystemExit(f"{paths.version_dir} exists; pass --force to rebuild it.")
        shutil.rmtree(paths.version_dir)

    df = dl.load_for_clinical_training("uci_multisite")
    x, y = dl.split_features_target(df)

    print(f"Tuning {ms.MODEL_NAMES[model]} on all sites ({N_TRIALS} trials)...")
    tuned = ms.tune(model, df, N_TRIALS)
    params = tuned["params"]
    print("  best params:", params, f"(mean held-out-site AUC {tuned['score']:.4f})")

    oof = ms.loso_oof(lambda: ms.make_pipeline(model, params, FEATURE_SET), df)
    site_thresholds = {
        site: round(ms.threshold_for_sensitivity(g[cfg.TARGET], oof.loc[g.index], TARGET_SENSITIVITY), 4)
        for site, g in df.groupby(cfg.SITE)
    }
    default_threshold = round(ms.threshold_for_sensitivity(y, oof, TARGET_SENSITIVITY), 4)
    print("  thresholds:", site_thresholds, "default:", default_threshold)

    pipeline = ms.make_pipeline(model, params, FEATURE_SET).fit(x, y)

    background = x.sample(N_BACKGROUND, random_state=ms.RANDOM_STATE)
    explainer = PipelineExplainer(pipeline, background)
    contrib = explainer.contributions(x)
    importance = contrib.abs().mean().sort_values(ascending=False)

    example_idx = df.index[(df[cfg.SITE] == "va_long_beach") & (df[cfg.TARGET] == 1)][0]
    example_row = x.loc[[example_idx]]
    example = {
        "patient_id": df.loc[example_idx, cfg.PATIENT_ID],
        "predicted_risk": round(float(pipeline.predict_proba(example_row)[0, 1]), 4),
        "base_log_odds": round(explainer.base_value, 4),
        "contributions": explainer.explain_one(example_row, top=len(explainer.features)),
    }

    paths.version_dir.mkdir(parents=True)
    joblib.dump(pipeline, paths.model_path)
    background.to_csv(paths.version_dir / "shap_background.csv", index=False)

    chosen_eval = evaluation["models"][model]
    metadata = {
        "model_name": ms.MODEL_NAMES[model],
        "model_version": VERSION,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "feature_set": FEATURE_SET,
        "model_features": explainer.features,
        "hyperparameters": params,
        "dataset": {
            "source": "uci_multisite",
            "n_patients": int(len(df)),
            "sites": df[cfg.SITE].value_counts().to_dict(),
        },
        "thresholds": {
            "target_sensitivity": TARGET_SENSITIVITY,
            "default": default_threshold,
            "by_site": site_thresholds,
            "note": ("A threshold carried to a new hospital can miss its target "
                     "(Hungary: 0.79 sensitivity). Set one from a local sample before use."),
        },
        "held_out_site_performance": {
            s: {k: v[k] for k in ("roc_auc", "roc_auc_ci95", "sensitivity", "specificity", "ece")}
            for s, v in chosen_eval["sites"].items()
        },
        "shap_mean_abs_log_odds": {k: round(float(v), 4) for k, v in importance.items()},
        "dependency_versions": artifacts._dependency_versions(),
        "random_seed": ms.RANDOM_STATE,
        "clinical_disclaimer": artifacts.CLINICAL_DISCLAIMER,
        "limitations": [
            "918 patients from four hospitals, collected around 1988.",
            "Mostly male (79%) and selected for angiography.",
            "Lower sensitivity for women (0.74 vs 0.90 for men) at the shared threshold.",
            "Risk levels and thresholds need local recalibration at a new hospital.",
        ],
    }
    paths.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    schema = artifacts.build_feature_schema()
    schema["model_features"] = explainer.features
    paths.schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    paths.metrics_path.write_text(json.dumps(chosen_eval, indent=2), encoding="utf-8")
    (cfg.PROJECT_ROOT / "models" / "current_model.json").write_text(json.dumps({
        "current_version": VERSION,
        "model_dir": str(paths.version_dir.relative_to(cfg.PROJECT_ROOT)),
        "model_name": ms.MODEL_NAMES[model],
    }, indent=2), encoding="utf-8")

    (REPORTS / "shap_summary.json").write_text(json.dumps({
        "mean_abs_log_odds": metadata["shap_mean_abs_log_odds"],
        "example_patient": example,
    }, indent=2, default=str), encoding="utf-8")
    plot_importance(importance)
    plot_example(example)
    print(f"Saved {paths.version_dir} and SHAP figures.")


CODES = {
    "sex": {0: "female", 1: "male"},
    "chest_pain_type": {1: "typical angina", 2: "atypical angina",
                        3: "non-anginal", 4: "asymptomatic"},
    "fasting_blood_sugar_gt_120_mg_per_dl": {0: "no", 1: "yes"},
    "exercise_induced_angina": {0: "no", 1: "yes"},
    "resting_ekg_results": {0: "normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
}


def display_value(feature: str, value) -> str:
    if value is None:
        return "not recorded"
    if feature in CODES:
        return CODES[feature].get(int(value), str(value))
    return f"{value:g}"


BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#262626", "#6b6b6b", "#e5e5e5"


def _style(ax) -> None:
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT, length=0)


def plot_importance(importance: pd.Series) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = importance[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    ax.barh([LABELS[f] for f in imp.index], imp.values, color=BLUE, height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_xlabel("Mean |SHAP value| (log-odds)", color=TEXT)
    fig.suptitle("What drives the model's predictions (all 918 patients)",
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_importance.png")
    plt.close(fig)


def plot_example(example: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = example["contributions"][::-1]
    vals = [c["contribution"] for c in items]
    names = [f"{LABELS[c['feature']]}: {display_value(c['feature'], c['value'])}"
             for c in items]
    colors = [ORANGE if v > 0 else BLUE for v in vals]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    ax.barh(names, vals, color=colors, height=0.6)
    ax.axvline(0, color="#bdbdbd", linewidth=1)
    lim = max(abs(v) for v in vals) * 1.25
    ax.set_xlim(-lim, lim)
    for i, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
    ax.set_xlabel("Contribution to log-odds  (orange raises risk, blue lowers it)", color=TEXT)
    fig.suptitle(f"Why patient {example['patient_id']} scored {example['predicted_risk']:.0%} risk",
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_example_patient.png")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        shap_summary = json.loads((REPORTS / "shap_summary.json").read_text(encoding="utf-8"))
        plot_importance(pd.Series(shap_summary["mean_abs_log_odds"]))
        plot_example(shap_summary["example_patient"])
    else:
        main(force="--force" in sys.argv)
