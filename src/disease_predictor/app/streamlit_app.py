"""Streamlit UI for the disease prediction & symptom checker.

Run (talks to the FastAPI backend):
    uvicorn disease_predictor.api.main:app --app-dir src --port 8000
    set API_URL=http://127.0.0.1:8000   (PowerShell: $env:API_URL="http://127.0.0.1:8000")
    streamlit run src/disease_predictor/app/streamlit_app.py

Without API_URL the app loads the models in-process (single-process deploys,
e.g. Streamlit Community Cloud). Both modes return identical results.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt  # noqa: E402
import httpx  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from disease_predictor.api.schemas import DISCLAIMER  # noqa: E402

API_URL = os.environ.get("API_URL", "").rstrip("/")
BLUE, RED = "#2a78d6", "#e34948"  # validated palette: sequential blue; diverging blue <-> red

ACTION_STYLE = {  # status: always icon + label, never colour alone
    "emergency": ("error", "🚨", "Emergency - seek care immediately"),
    "immediate_referral": ("error", "⚠️", "Immediate referral recommended"),
    "refer_specialist": ("warning", "⚠️", "Refer to a specialist"),
    "routine_follow_up": ("info", "ℹ️", "Routine follow-up"),
    "no_immediate_action_required": ("success", "✅", "No immediate action required"),
}


# ── backend: HTTP API or in-process service ──────────────────────────────
class ApiBackend:
    mode = "FastAPI"

    def __init__(self, url: str):
        self.client = httpx.Client(base_url=url, timeout=30)

    def _post(self, path: str, payload: dict) -> dict:
        r = self.client.post(path, json=payload)
        if r.status_code >= 400:
            raise RuntimeError(r.json().get("detail", r.text))
        return r.json()

    def symptoms(self):
        return self.client.get("/symptoms").json()["symptoms"]

    def model_info(self):
        return self.client.get("/model-info").json()

    def predict_symptoms(self, p):
        return self._post("/predict/symptoms", p)

    def predict_clinical(self, p):
        return self._post("/predict/clinical", p)

    def triage(self, text):
        return self._post("/triage", {"text": text})


class LocalBackend:
    mode = "in-process"

    def __init__(self):
        from disease_predictor.api.service import PredictionService, ensure_models

        # Fresh deploys (e.g. Streamlit Community Cloud) have no models/ yet:
        # download the public data and train the selected configs on first start.
        self.svc = PredictionService(ensure_models())

    def symptoms(self):
        return self.svc.symptoms

    def model_info(self):
        return self.svc.model_info()

    def predict_symptoms(self, p):
        return self.svc.predict_symptoms(p["symptoms"], p["top_k"], p["explain"])

    def predict_clinical(self, p):
        fields = {k: v for k, v in p.items() if k not in ("top_k", "explain")}
        return self.svc.predict_clinical(fields, p["top_k"], p["explain"])

    def triage(self, text):
        return self.svc.triage_text(text)


@st.cache_resource(show_spinner="Loading models...")
def get_backend():
    return ApiBackend(API_URL) if API_URL else LocalBackend()


# ── rendering helpers ────────────────────────────────────────────────────
def pretty(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def probability_chart(preds: list[dict]) -> alt.Chart:
    df = pd.DataFrame(preds)
    return (
        alt.Chart(df)
        .mark_bar(color=BLUE, cornerRadiusEnd=4)
        .encode(
            x=alt.X("probability:Q", title="Probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y(
                "disease:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220), scale=alt.Scale(paddingInner=0.3)
            ),
            tooltip=[
                alt.Tooltip("disease:N", title="Disease"),
                alt.Tooltip("probability:Q", title="Probability", format=".1%"),
            ],
        )
        .properties(height=max(160, 48 * len(df)))
    )


def shap_chart(contribs: list[dict]) -> alt.Chart:
    df = pd.DataFrame(contribs)
    df["feature"] = df["feature"].map(pretty)
    df["direction"] = df["shap_value"].map(lambda v: "towards" if v >= 0 else "away from")
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("shap_value:Q", title="SHAP contribution"),
            y=alt.Y(
                "feature:N",
                sort=alt.EncodingSortField("shap_value", op="max", order="descending"),
                title=None,
                axis=alt.Axis(labelLimit=220),
                scale=alt.Scale(paddingInner=0.3),
            ),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["towards", "away from"], range=[BLUE, RED]),
                legend=alt.Legend(title="Pushes prediction", orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("value:Q", title="Input value"),
                alt.Tooltip("shap_value:Q", title="SHAP", format="+.3f"),
                "direction:N",
            ],
        )
        .properties(height=max(160, 44 * len(df)))
    )


def show_triage(triage: dict) -> None:
    kind, icon, label = ACTION_STYLE.get(triage["action"], ("info", "ℹ️", triage["action"]))
    getattr(st, kind)(f"**{label}**", icon=icon)
    for f in triage["findings"]:
        st.markdown(
            f"- **{pretty(f['label'])}** - {f['reason']}"
            + (f"  \n  _{f['recommendation']}_" if f.get("recommendation") else "")
        )


def show_result(res: dict) -> None:
    for w in res.get("warnings", []):
        st.warning(w, icon="⚠️")
    show_triage(res["triage"])
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Most likely")
        st.altair_chart(
            probability_chart(res["predictions"]), width="stretch", height=max(160, 48 * len(res["predictions"]))
        )
    with right:
        exp = res.get("explanation")
        if exp:
            st.subheader(f"Why {exp['explained_class']}?")
            st.altair_chart(
                shap_chart(exp["contributions"]), width="stretch", height=max(160, 44 * len(exp["contributions"])) + 40
            )
            st.caption(
                f"SHAP values ({exp['units']} units). Blue features push towards "
                f"{exp['explained_class']}, red features push away."
            )
    with st.expander("Table view"):
        st.dataframe(
            pd.DataFrame(res["predictions"]).style.format({"probability": "{:.1%}"}), hide_index=True, width="stretch"
        )
        if res.get("explanation"):
            st.dataframe(pd.DataFrame(res["explanation"]["contributions"]), hide_index=True, width="stretch")


# ── page ─────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Symptom Checker", page_icon="🩺", layout="wide")
st.title("🩺 Disease Prediction & Symptom Checker")
st.caption(DISCLAIMER)

try:
    backend = get_backend()
except Exception as exc:  # noqa: BLE001 - show a readable message instead of a stack trace
    st.error(f"Could not start the backend: {exc}")
    st.stop()

with st.sidebar:
    st.header("About")
    st.markdown(f"Backend: **{backend.mode}**" + (f"  \n`{API_URL}`" if API_URL else ""))
    info = backend.model_info()
    sm, cm = info["symptom_model"], info["clinical_model"]
    st.markdown(f"**Symptom model** - {pretty(sm['model'])}, {sm['n_classes']} diseases, {sm['n_features']} symptoms")
    st.markdown(f"**Clinical model** - {pretty(cm['model'])}, {cm['n_classes']} diagnoses + guideline rules")
    st.markdown(
        "Every prediction is explained with SHAP. Red-flag rules escalate urgent cases regardless of the model output."
    )

tab_sym, tab_clin, tab_text = st.tabs(["Symptom checker", "Clinical triage", "Quick triage (text)"])

with tab_sym:
    vocab = backend.symptoms()
    chosen = st.multiselect(
        "What symptoms do you have?", vocab, format_func=pretty, placeholder="Start typing, e.g. fever, cough, rash..."
    )
    top_k = st.slider("Diseases to show", 1, 10, 3, key="k_sym")
    if st.button("Check symptoms", type="primary", disabled=not chosen):
        with st.spinner("Predicting..."):
            res = backend.predict_symptoms({"symptoms": chosen, "top_k": top_k, "explain": True})
        show_result(res)
    elif not chosen:
        st.info("Pick at least one symptom. Three or more give more reliable results.", icon="ℹ️")

with tab_clin:
    with st.form("clinical"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 1, 120, 45)
        gender = c1.selectbox("Gender (used by anaemia rule only)", ["-", "F", "M"])
        bmi = c1.number_input("BMI", 10.0, 70.0, 26.0, 0.1)
        bp_s = c2.number_input("BP systolic (mmHg)", 60, 260, 120)
        bp_d = c2.number_input("BP diastolic (mmHg)", 30, 160, 78)
        spo2 = c2.number_input("SpO2 (%)", 50, 100, 97)
        glucose = c3.number_input("Glucose (mg/dL)", 20, 600, 90)
        hba1c = c3.number_input("HbA1c (%)", 3.0, 20.0, 5.2, 0.1)
        hb = c3.number_input("Haemoglobin (g/dL, 0 = not measured)", 0.0, 25.0, 0.0, 0.1)
        st.markdown("**Symptoms**")
        cols = st.columns(7)
        flags = {
            k: int(cols[i].checkbox(pretty(k)))
            for i, k in enumerate(["fever", "cough", "fatigue", "breathlessness", "chest_pain", "nausea", "headache"])
        }
        submitted = st.form_submit_button("Assess patient", type="primary")
    if submitted:
        payload = {
            "age": age,
            "gender": None if gender == "-" else gender,
            **flags,
            "bmi": bmi,
            "bp_systolic": bp_s,
            "bp_diastolic": bp_d,
            "spo2": spo2,
            "glucose_mg_dl": glucose,
            "hba1c": hba1c,
            "haemoglobin": hb or None,
            "top_k": 3,
            "explain": True,
        }
        with st.spinner("Assessing..."):
            show_result(backend.predict_clinical(payload))

with tab_text:
    st.markdown("Paste vitals as `Key:value` pairs - guideline rules only, no ML model.")
    examples = {
        "Pneumonia risk": "Age:45 Fever:1 Cough:1 Breathlessness:1 SpO2:93 BP:128/82",
        "Hypertension": "BP_systolic:158, BP_diastolic:98, Age:55, Headache:1",
        "Anaemia": "Haemoglobin:9.2 g/dL, Fatigue:1, Pallor:1, Age:28 Gender:F",
        "Healthy": "SpO2:97, No fever, No cough, Glucose:85, BMI:22.4, Age:30",
    }
    pick = st.selectbox("Example", list(examples))
    text = st.text_area("Vitals", examples[pick], height=80)
    if st.button("Run triage rules", type="primary"):
        try:
            res = backend.triage(text)
            show_triage(res["triage"])
            with st.expander("Parsed values"):
                st.json(res["parsed"])
        except RuntimeError as exc:
            st.error(str(exc))
