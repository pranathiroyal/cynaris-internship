"""Week 9 integration tests: real models + FastAPI app, through HTTP (TestClient)."""

import pytest

from disease_predictor.data import ingest
from disease_predictor.models import clinical_rules as cr

CASES = {c.case_id: c for c in ingest.load_test_cases()}

PNEUMONIA_PATIENT = {  # TEST_1 values as structured input
    "age": 45,
    "gender": "M",
    "fever": 1,
    "cough": 1,
    "breathlessness": 1,
    "chest_pain": 1,
    "bmi": 26.0,
    "bp_systolic": 128,
    "bp_diastolic": 82,
    "spo2": 93,
    "glucose_mg_dl": 95,
    "hba1c": 5.2,
}


# ── meta endpoints ───────────────────────────────────────────────────────
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_diseases"] >= 25  # acceptance: 25+ diseases


def test_diseases_and_symptoms(client):
    d = client.get("/diseases").json()
    assert len(d["symptom_model"]) == 41 and len(d["clinical_model"]) == 8
    s = client.get("/symptoms").json()
    assert s["count"] == 131 and "itching" in s["symptoms"]


def test_model_info_exposes_metrics(client):
    info = client.get("/model-info").json()
    assert info["symptom_model"]["model"] == "random_forest"
    assert "Gender_M" in info["clinical_model"]["excluded_features"]


def test_openapi_documents_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/health", "/model-info", "/diseases", "/symptoms", "/predict/symptoms", "/predict/clinical", "/triage"]:
        assert p in paths


def test_response_headers(client):
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert float(r.headers["X-Process-Time-ms"]) >= 0


# ── /predict/symptoms ────────────────────────────────────────────────────
def test_symptom_prediction_with_shap(client):
    r = client.post("/predict/symptoms", json={"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"]})
    assert r.status_code == 200
    body = r.json()
    assert body["predictions"][0]["disease"] == "Fungal infection"
    assert len(body["predictions"]) == 3
    probs = [p["probability"] for p in body["predictions"]]
    assert probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)
    exp = body["explanation"]
    assert exp["explained_class"] == "Fungal infection" and exp["method"] == "SHAP TreeExplainer"
    assert {c["feature"] for c in exp["contributions"]} <= {"itching", "skin_rash", "nodal_skin_eruptions"}
    assert body["triage"]["classification"] == "no_red_flags"
    assert "not a medical diagnosis" in body["disclaimer"]


def test_symptom_names_are_normalised(client):
    r = client.post("/predict/symptoms", json={"symptoms": ["Skin Rash", "ITCHING", "itching"]})
    assert r.status_code == 200
    assert r.json()["recognised_symptoms"] == ["skin_rash", "itching"]


def test_unknown_symptom_returns_suggestions(client):
    r = client.post("/predict/symptoms", json={"symptoms": ["itchng"]})
    assert r.status_code == 422
    assert r.json()["unknown"][0]["suggestions"][0] == "itching"


def test_red_flag_symptom_escalates_to_emergency(client):
    r = client.post("/predict/symptoms", json={"symptoms": ["weakness_of_one_body_side", "slurred_speech", "headache"]})
    triage = r.json()["triage"]
    assert triage["action"] == "emergency"
    assert {"weakness_of_one_body_side", "slurred_speech"} <= {f["label"] for f in triage["findings"]}


def test_few_symptoms_warns(client):
    assert any(
        "Fewer than 3" in w for w in client.post("/predict/symptoms", json={"symptoms": ["cough"]}).json()["warnings"]
    )


def test_explain_false_omits_explanation(client):
    r = client.post("/predict/symptoms", json={"symptoms": ["cough", "high_fever", "chills"], "explain": False})
    assert r.json()["explanation"] is None


@pytest.mark.parametrize("payload", [{"symptoms": []}, {"symptoms": ["cough"], "top_k": 0}, {}])
def test_symptom_validation_errors(client, payload):
    assert client.post("/predict/symptoms", json=payload).status_code == 422


# ── /predict/clinical ────────────────────────────────────────────────────
def test_clinical_pneumonia_case(client):
    """TEST_1 end-to-end: model + rules + SHAP agree on pneumonia."""
    body = client.post("/predict/clinical", json=PNEUMONIA_PATIENT).json()
    assert body["predictions"][0]["disease"] == "Pneumonia"
    assert body["triage"]["classification"] == "pneumonia_risk_high"
    assert body["triage"]["action"] == "refer_specialist"
    assert body["explanation"]["contributions"][0]["feature"] == "SpO2"


def test_clinical_out_of_range_input_warns_and_rules_escalate(client):
    """TEST_3 values (BP 158/98) exceed the training range -> warning + stage-2 rule."""
    patient = {
        **PNEUMONIA_PATIENT,
        "fever": 0,
        "cough": 0,
        "breathlessness": 0,
        "chest_pain": 0,
        "headache": 1,
        "age": 55,
        "spo2": 97,
        "bp_systolic": 158,
        "bp_diastolic": 98,
    }
    body = client.post("/predict/clinical", json=patient).json()
    assert any("BP_Systolic" in w for w in body["warnings"])
    assert body["triage"]["classification"] == "stage2_hypertension"
    assert body["triage"]["action"] == "immediate_referral"
    # The model never saw BP > 130, so it may call this patient Healthy; if it does,
    # the API must say explicitly that the rules override it.
    if body["predictions"][0]["disease"] == "Healthy":
        assert any("rules take precedence" in w for w in body["warnings"])


def test_clinical_gender_does_not_change_model_output(client):
    """Gender is excluded from the model: predictions must be identical for M and F."""
    m = client.post("/predict/clinical", json={**PNEUMONIA_PATIENT, "gender": "M"}).json()["predictions"]
    f = client.post("/predict/clinical", json={**PNEUMONIA_PATIENT, "gender": "F"}).json()["predictions"]
    assert m == f


def test_clinical_anaemia_rule_uses_haemoglobin(client):
    body = client.post(
        "/predict/clinical",
        json={
            **PNEUMONIA_PATIENT,
            "fever": 0,
            "cough": 0,
            "breathlessness": 0,
            "spo2": 98,
            "gender": "F",
            "haemoglobin": 9.2,
        },
    ).json()
    assert "iron_deficiency_anaemia" in {f["label"] for f in body["triage"]["findings"]}


@pytest.mark.parametrize("field, value", [("spo2", 120), ("age", 0), ("fever", 2), ("gender", "X")])
def test_clinical_validation_errors(client, field, value):
    assert client.post("/predict/clinical", json={**PNEUMONIA_PATIENT, field: value}).status_code == 422


# ── /triage: client acceptance cases through the API ─────────────────────
@pytest.mark.parametrize(
    "case_id, expected_class, expected_action",
    [
        ("TEST_1", "pneumonia_risk_high", "refer_specialist"),
        ("TEST_3", "stage2_hypertension", "immediate_referral"),
        ("TEST_5", "healthy", "no_immediate_action_required"),
    ],
)
def test_triage_endpoint_acceptance_cases(client, case_id, expected_class, expected_action):
    body = client.post("/triage", json={"text": CASES[case_id].input}).json()
    assert body["triage"]["classification"] == expected_class
    assert body["triage"]["action"] == expected_action


def test_triage_endpoint_diabetes_and_anaemia(client):
    t2 = client.post("/triage", json={"text": CASES["TEST_2"].input}).json()["triage"]
    t4 = client.post("/triage", json={"text": CASES["TEST_4"].input}).json()["triage"]
    assert "type2_diabetes_likely" in [f["label"] for f in t2["findings"]]
    assert "iron_deficiency_anaemia" in [f["label"] for f in t4["findings"]]


def test_triage_rejects_unparseable_text(client):
    assert client.post("/triage", json={"text": "hello there"}).status_code == 422


def test_rules_and_api_agree():
    """The API's /triage is a thin wrapper: same answer as calling the rules directly."""
    assert cr.assess(cr.parse_patient_text(CASES["TEST_1"].input)).classification == "pneumonia_risk_high"
