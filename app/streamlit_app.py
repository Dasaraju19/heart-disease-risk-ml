"""Streamlit screen for the heart disease risk model.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.predictor import LABELS, NEW_SITE, InvalidPatient, Predictor, train_if_missing  # noqa: E402
from ml.dataset_config import NUMERIC_RANGES  # noqa: E402

ORANGE, BLUE = "#F47230", "#1B64BE"

SITE_NAMES = {
    NEW_SITE: "New hospital (default threshold)",
    "cleveland": "Cleveland Clinic",
    "hungary": "Hungarian Institute of Cardiology",
    "switzerland": "Zurich / Basel",
    "va_long_beach": "VA Long Beach",
}
CHOICES = {
    "sex": {0: "Female", 1: "Male"},
    "chest_pain_type": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fasting_blood_sugar_gt_120_mg_per_dl": {0: "No", 1: "Yes"},
    "resting_ekg_results": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exercise_induced_angina": {0: "No", 1: "Yes"},
}
NUMBERS = {  # field: (unit, step)
    "age": ("years", 1.0),
    "resting_blood_pressure": ("mm Hg", 1.0),
    "serum_cholesterol_mg_per_dl": ("mg/dl", 1.0),
    "max_heart_rate_achieved": ("bpm", 1.0),
    "oldpeak_eq_st_depression": ("mm", 0.1),
}
REQUIRED = {"age", "sex", "chest_pain_type"}
FIELD_ORDER = [
    "age", "sex", "chest_pain_type", "resting_blood_pressure", "serum_cholesterol_mg_per_dl",
    "fasting_blood_sugar_gt_120_mg_per_dl", "resting_ekg_results", "max_heart_rate_achieved",
    "exercise_induced_angina", "oldpeak_eq_st_depression",
]
EXAMPLES = {
    "High-risk patient": {
        "age": 62.0, "sex": 1, "chest_pain_type": 4, "resting_blood_pressure": 150.0,
        "serum_cholesterol_mg_per_dl": 285.0, "fasting_blood_sugar_gt_120_mg_per_dl": 1,
        "resting_ekg_results": 2, "max_heart_rate_achieved": 118.0,
        "exercise_induced_angina": 1, "oldpeak_eq_st_depression": 2.4,
    },
    "Low-risk patient": {
        "age": 41.0, "sex": 0, "chest_pain_type": 2, "resting_blood_pressure": 118.0,
        "serum_cholesterol_mg_per_dl": 204.0, "fasting_blood_sugar_gt_120_mg_per_dl": 0,
        "resting_ekg_results": 0, "max_heart_rate_achieved": 172.0,
        "exercise_induced_angina": 0, "oldpeak_eq_st_depression": 0.0,
    },
    "Missing tests": {
        "age": 57.0, "sex": 1, "chest_pain_type": 3, "resting_blood_pressure": 135.0,
        "serum_cholesterol_mg_per_dl": None, "fasting_blood_sugar_gt_120_mg_per_dl": None,
        "resting_ekg_results": None, "max_heart_rate_achieved": 140.0,
        "exercise_induced_angina": 0, "oldpeak_eq_st_depression": 1.0,
    },
}


@st.cache_resource
def load_predictor() -> Predictor:
    with st.spinner("First start: training the model, this takes about a minute..."):
        train_if_missing()
    return Predictor.load()


def load_example(name: str) -> None:
    for field, value in EXAMPLES[name].items():
        st.session_state[field] = value


def describe(field: str, value) -> str:
    if value is None:
        return "not recorded"
    if field in CHOICES:
        return CHOICES[field].get(int(value), str(value))
    unit = NUMBERS[field][0]
    return f"{value:g} {unit}"


def patient_form(predictor: Predictor) -> dict:
    st.subheader("Patient")
    st.caption("Load an example, or enter values. Leave optional fields empty if not recorded.")
    cols = st.columns(len(EXAMPLES))
    for col, name in zip(cols, EXAMPLES):
        col.button(name, on_click=load_example, args=(name,), use_container_width=True)

    if "age" not in st.session_state:
        load_example("High-risk patient")

    patient = {}
    grid = st.columns(2)
    for i, field in enumerate(FIELD_ORDER):
        label = LABELS[field] + ("" if field in REQUIRED else " (optional)")
        with grid[i % 2]:
            if field in NUMBERS:
                unit, step = NUMBERS[field]
                lo, hi = (float(v) for v in NUMERIC_RANGES[field])
                value = st.number_input(f"{label}, {unit}", min_value=lo, max_value=hi,
                                        step=step, key=field, format="%.1f" if step < 1 else "%.0f",
                                        placeholder="Not recorded")
                if value is None and field not in REQUIRED:
                    fill = predictor.fill_values[field]
                    st.caption(f"Not recorded: will use {fill:g} (training median)")
            else:
                value = st.selectbox(label, list(CHOICES[field]), key=field,
                                     format_func=CHOICES[field].get, placeholder="Not recorded")
                if value is None and field not in REQUIRED:
                    fill = CHOICES[field][int(predictor.fill_values[field])]
                    st.caption(f"Not recorded: will use \"{fill}\" (most common)")
            if value is not None:
                patient[field] = value
    return patient


def shap_chart(explanation: list[dict]) -> alt.Chart:
    rows = pd.DataFrame([{
        "name": f"{c['label']}: {describe(c['feature'], c['value'])}",
        "contribution": c["contribution"],
        "effect": "Raises risk" if c["contribution"] > 0 else "Lowers risk",
    } for c in explanation])
    order = rows.sort_values("contribution", key=abs, ascending=False)["name"].tolist()
    return (
        alt.Chart(rows)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("contribution:Q", title="Contribution to log-odds"),
            y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
            color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                        range=[ORANGE, BLUE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("name:N", title="Input"),
                     alt.Tooltip("contribution:Q", title="Log-odds", format="+.3f")],
        )
        .properties(height=alt.Step(30))
    )


def show_result(predictor: Predictor, patient: dict, site: str) -> None:
    st.subheader("Result")
    try:
        pred = predictor.predict(patient, site=site)
    except InvalidPatient as e:
        st.error("Fix these inputs to get a score:\n\n" + "\n".join(f"- {m}" for m in e.errors))
        return

    left, right = st.columns(2)
    left.metric("Estimated risk of heart disease", f"{pred.probability:.0%}")
    right.metric("Screening threshold", f"{pred.threshold:.0%}",
                 help="Set so that about 90% of sick patients at this hospital score above it.")
    st.progress(pred.probability)

    if pred.decision == "refer":
        st.error(f"**Refer for further testing.** Risk is above the {pred.threshold:.0%} screening "
                 f"threshold ({pred.risk_band} risk).", icon="⚠️")
    else:
        st.success(f"**Below the screening threshold** of {pred.threshold:.0%}.", icon="✅")
    for w in pred.warnings:
        st.warning(w)

    st.markdown("**Why this score**")
    st.caption("Each bar is one input's push on the score. Orange raises risk, blue lowers it. "
               "Bars add up exactly to the model output (SHAP).")
    st.altair_chart(shap_chart(pred.explanation), use_container_width=True)

    if pred.imputed:
        filled = ", ".join(f"{LABELS[f]} = {describe(f, v)}" for f, v in pred.imputed.items())
        st.caption(f"Filled in for missing values: {filled}")


def model_card(predictor: Predictor) -> None:
    info = predictor.model_info()
    with st.expander("About this model"):
        st.markdown(
            f"**{info['model']} {info['version']}**, trained on "
            f"{info['trained_on'].get('n_patients', '?')} patients from 4 hospitals "
            "(UCI Heart Disease, collected around 1988)."
        )
        perf = info["held_out_site_performance"]
        if perf:
            st.markdown("Accuracy at a hospital the model never saw during training:")
            st.dataframe(pd.DataFrame([{
                "Hospital": SITE_NAMES.get(s, s),
                "AUC": round(v["roc_auc"], 2),
                "95% CI": f"{v['roc_auc_ci95'][0]:.2f}–{v['roc_auc_ci95'][1]:.2f}",
                "Sensitivity": round(v["sensitivity"], 2),
                "Specificity": round(v["specificity"], 2),
            } for s, v in perf.items()]), hide_index=True, use_container_width=True)
        st.markdown("**Known limitations**")
        st.markdown("\n".join(f"- {line}" for line in info["limitations"]))
        st.caption(info["disclaimer"])


def main() -> None:
    st.set_page_config(page_title="Heart Risk Check", page_icon="❤️", layout="wide")
    st.title("Heart Risk Check")
    st.caption("Multi-hospital model v2 · Logistic Regression · 918 patients, 4 hospitals")
    st.info("Research prototype, not a diagnostic device. Do not use for patient care.")

    try:
        predictor = load_predictor()
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load the model: {e}")
        st.stop()

    site = st.selectbox("Hospital", list(SITE_NAMES), format_func=SITE_NAMES.get,
                        help="Decides which screening threshold is used.")
    form_col, result_col = st.columns([5, 6], gap="large")
    with form_col:
        patient = patient_form(predictor)
    with result_col:
        show_result(predictor, patient, site)
        model_card(predictor)


main()
