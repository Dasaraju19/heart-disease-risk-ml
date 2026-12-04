"""Honest evaluation of the multi-site model (nested leave-one-site-out).

For each hospital in turn:
1. Hold it out completely.
2. On the other three, tune Logistic Regression and LightGBM with Optuna,
   scoring each trial by AUC on hospitals left out of that trial's training.
3. Pick a screening threshold (sensitivity >= 90%) from out-of-site
   predictions on those three hospitals.
4. Fit on the three hospitals and score the held-out one.

The held-out hospital never influences tuning, thresholds or model choice.

Then, for the chosen model:
- per-site recalibration using a small local sample (30% of the site)
- sensitivity / specificity / AUC by sex and age group

Model choice rule (fixed before running): highest mean AUC over held-out
sites with at least 15 patients per class; LightGBM must beat Logistic
Regression by 0.01 or more to be chosen.

Outputs: reports/model_v2_evaluation.json,
         reports/figures/screening_threshold_by_site.png,
         reports/figures/recalibration_by_site.png

Run:
    python scripts/evaluate_model_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import data_loader as dl  # noqa: E402
from ml import dataset_config as cfg  # noqa: E402
from ml import multisite as ms  # noqa: E402

N_TRIALS = {"logreg": 25, "lightgbm": 40}
TARGET_SENSITIVITY = 0.90
MIN_GAIN_FOR_LIGHTGBM = 0.01
LOCAL_FRACTION = 0.30
N_RECAL_REPEATS = 50

REPORTS = cfg.PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
SITE_NAMES = {"cleveland": "Cleveland", "hungary": "Hungary",
              "switzerland": "Switzerland", "va_long_beach": "VA Long Beach"}


def outer_fold(model: str, site: str, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    tuned = ms.tune(model, train, N_TRIALS[model])
    params = tuned["params"]

    inner_oof = ms.loso_oof(lambda: ms.make_pipeline(model, params), train)
    threshold = ms.threshold_for_sensitivity(train[cfg.TARGET], inner_oof, TARGET_SENSITIVITY)

    x_tr, y_tr = dl.split_features_target(train)
    x_te, y_te = dl.split_features_target(test)
    prob = ms.make_pipeline(model, params).fit(x_tr, y_tr).predict_proba(x_te)[:, 1]
    return {"model": model, "site": site, "params": params,
            "inner_score": tuned["score"], "threshold": threshold,
            "index": list(test.index), "prob": prob.tolist()}


def site_metrics(y, prob, threshold) -> dict:
    y = np.asarray(y)
    prob = np.asarray(prob)
    sens, spec = ms.sens_spec(y, (prob >= threshold).astype(int))
    return {
        "n": int(len(y)),
        "n_healthy": int((y == 0).sum()),
        "disease_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "roc_auc_ci95": ms.bootstrap_auc_ci(y, prob),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "ece": round(ms.expected_calibration_error(y, prob), 4),
        "mean_predicted_risk": round(float(prob.mean()), 4),
        "threshold": round(float(threshold), 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "reliable": ms.is_reliable(y),
    }


def recalibration_study(df: pd.DataFrame) -> dict:
    """Use 30% of each site as a local sample, evaluate on the other 70%.

    Compares (a) the threshold carried over from other hospitals with (b) a
    threshold set on the local sample, and refits the intercept on the same
    sample. Recalibration is monotonic, so it does not change which patients
    a threshold flags; the two steps fix different things.
    """
    out = {}
    for site, g in df.groupby(cfg.SITE):
        y = g[cfg.TARGET].to_numpy()
        p = g["prob"].to_numpy()
        carried = float(g["threshold"].iloc[0])
        splitter = StratifiedShuffleSplit(
            n_splits=N_RECAL_REPEATS, test_size=1 - LOCAL_FRACTION, random_state=ms.RANDOM_STATE)
        rows = []
        for local_idx, eval_idx in splitter.split(p, y):
            new = ms.recalibrate_intercept(y[local_idx], p[local_idx], p[eval_idx])
            ye = y[eval_idx]
            local_t = ms.threshold_for_sensitivity(y[local_idx], p[local_idx], TARGET_SENSITIVITY)
            sens_c, spec_c = ms.sens_spec(ye, (p[eval_idx] >= carried).astype(int))
            sens_l, spec_l = ms.sens_spec(ye, (p[eval_idx] >= local_t).astype(int))
            rows.append({
                "sensitivity_carried_threshold": sens_c,
                "specificity_carried_threshold": spec_c,
                "sensitivity_local_threshold": sens_l,
                "specificity_local_threshold": spec_l,
                "brier_before": brier_score_loss(ye, p[eval_idx]),
                "brier_after": brier_score_loss(ye, new),
                "ece_before": ms.expected_calibration_error(ye, p[eval_idx]),
                "ece_after": ms.expected_calibration_error(ye, new),
                "mean_pred_before": p[eval_idx].mean(),
                "mean_pred_after": new.mean(),
                "observed_rate": ye.mean(),
            })
        r = pd.DataFrame(rows).mean()
        out[site] = {k: round(float(v), 4) for k, v in r.items()}
        out[site]["n_local"] = int(round(len(y) * LOCAL_FRACTION))
    return out


def subgroup_table(df: pd.DataFrame, column: str) -> dict:
    out = {}
    for level, g in df.groupby(column, observed=True):
        y = g[cfg.TARGET].to_numpy()
        sens, spec = ms.sens_spec(y, g["pred"].to_numpy())
        out[str(level)] = {
            "n": int(len(g)),
            "n_healthy": int((y == 0).sum()),
            "disease_rate": round(float(y.mean()), 4),
            "roc_auc": round(float(roc_auc_score(y, g["prob"])), 4)
            if len(np.unique(y)) == 2 else None,
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
        }
    return out


def main() -> None:
    df = dl.load_for_clinical_training("uci_multisite")
    jobs = [(m, s, tr, te) for m in N_TRIALS for s, tr, te in ms.loso_splits(df)]
    print(f"Running {len(jobs)} outer folds (tuning inside each)...")
    folds = Parallel(n_jobs=-1)(delayed(outer_fold)(*j) for j in jobs)

    results: dict = {"target_sensitivity": TARGET_SENSITIVITY, "models": {}}
    preds: dict[str, pd.DataFrame] = {}
    for model in N_TRIALS:
        frame = df[[cfg.SITE, cfg.TARGET, "sex", "age"]].copy()
        frame["prob"] = np.nan
        frame["threshold"] = np.nan
        per_site = {}
        for f in (f for f in folds if f["model"] == model):
            frame.loc[f["index"], "prob"] = f["prob"]
            frame.loc[f["index"], "threshold"] = f["threshold"]
            g = frame.loc[f["index"]]
            per_site[f["site"]] = site_metrics(g[cfg.TARGET], g["prob"], f["threshold"])
            per_site[f["site"]]["best_params"] = f["params"]
        frame["pred"] = (frame["prob"] >= frame["threshold"]).astype(int)
        preds[model] = frame
        reliable = [v["roc_auc"] for v in per_site.values() if v["reliable"]]
        results["models"][model] = {
            "name": ms.MODEL_NAMES[model],
            "mean_auc_reliable_sites": round(float(np.mean(reliable)), 4),
            "sites": per_site,
        }
        print(f"{ms.MODEL_NAMES[model]:<20} mean held-out AUC "
              f"{results['models'][model]['mean_auc_reliable_sites']:.4f} | "
              + "  ".join(f"{s}={v['roc_auc']:.3f} (sens {v['sensitivity']:.2f}, "
                          f"spec {v['specificity']:.2f})" for s, v in per_site.items()))

    lr = results["models"]["logreg"]["mean_auc_reliable_sites"]
    gbm = results["models"]["lightgbm"]["mean_auc_reliable_sites"]
    chosen = "lightgbm" if gbm - lr >= MIN_GAIN_FOR_LIGHTGBM else "logreg"
    results["chosen_model"] = chosen
    results["choice_rule"] = (
        f"LightGBM only if its mean AUC beats Logistic Regression by >= "
        f"{MIN_GAIN_FOR_LIGHTGBM} (gap was {gbm - lr:+.4f})")
    print(f"\nChosen: {ms.MODEL_NAMES[chosen]} ({results['choice_rule']})")

    best = preds[chosen].copy()
    best["age_group"] = ms.age_group(best["age"])
    best["sex_label"] = best["sex"].map({0: "female", 1: "male"})
    results["recalibration"] = recalibration_study(best)
    results["fairness"] = {
        "by_sex": subgroup_table(best, "sex_label"),
        "by_age_group": subgroup_table(best, "age_group"),
    }

    (REPORTS / "model_v2_evaluation.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    plot_threshold(results, chosen)
    plot_recalibration(results)
    print("Written: reports/model_v2_evaluation.json and two figures")


# Plots: categorical slots 1-2 of the validated palette, plus text greys.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#262626", "#6b6b6b", "#e5e5e5"


def _style(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT, length=0)


def plot_threshold(results: dict, chosen: str) -> None:
    """Two panels: threshold carried over from other hospitals vs set locally."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = results["recalibration"]
    sites = results["models"][chosen]["sites"]
    keys = list(SITE_NAMES)
    x = np.arange(len(keys))
    panels = (
        ("Threshold carried over from the other hospitals", "carried_threshold"),
        ("Threshold set on a 30% local sample", "local_threshold"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    for ax, (title, suffix) in zip(axes, panels):
        ax.axhline(TARGET_SENSITIVITY, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        for offset, metric, color, marker, label in (
                (-0.2, "sensitivity", BLUE, "o", "Sensitivity (sick patients caught)"),
                (0.12, "specificity", ORANGE, "s", "Specificity (healthy patients cleared)")):
            vals = [rc[k][f"{metric}_{suffix}"] for k in keys]
            ax.scatter(x + offset, vals, s=60, color=color, marker=marker, label=label,
                       edgecolors="white", linewidths=2, zorder=3)
            for xi, v in zip(x + offset, vals):
                ax.text(xi + 0.07, v, f"{v:.2f}", ha="left", va="center",
                        fontsize=7.5, color=TEXT, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_xticks(x, [f"{SITE_NAMES[k]}\n{sites[k]['n_healthy']} healthy" for k in keys],
                      fontsize=8, color=TEXT)
        ax.set_xlim(-0.5, len(keys) - 0.5)
        ax.set_ylim(0, 1.08)
        _style(ax)
    axes[0].set_ylabel("Rate on held-out patients", color=TEXT)
    axes[0].text(-0.45, TARGET_SENSITIVITY + 0.015, "target 0.90", color=MUTED,
                 fontsize=8, va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle(f"{ms.MODEL_NAMES[chosen]}: a locally set threshold keeps sensitivity near 0.90 everywhere",
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "screening_threshold_by_site.png")
    plt.close(fig)


def plot_recalibration(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = results["recalibration"]
    keys = list(SITE_NAMES)
    y = np.arange(len(keys))[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for yi, k in zip(y, keys):
        r = rc[k]
        ax.plot([r["mean_pred_before"], r["mean_pred_after"]], [yi, yi],
                color=GRID, linewidth=3, zorder=1)
        ax.scatter(r["observed_rate"], yi, marker="|", s=400, color=TEXT, zorder=2,
                   linewidths=2, label="Observed disease rate" if k == keys[0] else None)
        ax.scatter(r["mean_pred_before"], yi, s=70, color=ORANGE, marker="s", zorder=3,
                   edgecolors="white", linewidths=2,
                   label="Mean predicted risk, as trained" if k == keys[0] else None)
        ax.scatter(r["mean_pred_after"], yi, s=70, color=BLUE, marker="o", zorder=3,
                   edgecolors="white", linewidths=2,
                   label="After recalibrating on 30% local sample" if k == keys[0] else None)
    ax.set_yticks(y, [f"{SITE_NAMES[k]}\n(local sample ~{rc[k]['n_local']})" for k in keys],
                  fontsize=9, color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_xlabel("Risk / disease rate", color=TEXT)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, length=0)
    fig.suptitle("Recalibration closes the gap between predicted and observed risk",
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "recalibration_by_site.png")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        res = json.loads((REPORTS / "model_v2_evaluation.json").read_text(encoding="utf-8"))
        plot_threshold(res, res["chosen_model"])
        plot_recalibration(res)
    else:
        main()
