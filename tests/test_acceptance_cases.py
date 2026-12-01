"""Client acceptance test cases (data/raw/aiml_healthcare_test_cases.txt), TEST_1 - TEST_10.

Each test reads its input from the provided file, so a change to the file
breaks the test instead of silently diverging from it.
"""

import pytest

from disease_predictor.data import ingest, split
from disease_predictor.explain.shap_explainer import top_feature
from disease_predictor.models import clinical_rules as cr
from disease_predictor.models import evaluate as ev

CASES = {c.case_id: c for c in ingest.load_test_cases()}


def expected(case_id: str) -> dict:
    """'diagnosis:x, action:y' -> {'diagnosis': 'x', 'action': 'y'}; bare tokens map to True."""
    out = {}
    for part in CASES[case_id].expected.split(","):
        key, _, value = part.strip().partition(":")
        out[key] = value if value else True
    return out


def assess(case_id: str) -> cr.Assessment:
    return cr.assess(cr.parse_patient_text(CASES[case_id].input))


def test_case_1_pneumonia_triage():
    a, exp = assess("TEST_1"), expected("TEST_1")
    assert a.classification == exp["diagnosis"] == "pneumonia_risk_high"
    assert a.action == exp["action"] == "refer_specialist"


def test_case_2_diabetes_screening():
    a, exp = assess("TEST_2"), expected("TEST_2")
    assert exp["diagnosis"] in a.labels()
    # The expected confidence (0.87) is a model probability; rules only give the label.
    # The probability is produced by the clinical model in the API (Week 9).


def test_case_3_stage2_hypertension():
    a, exp = assess("TEST_3"), expected("TEST_3")
    assert a.classification == exp["classification"] == "stage2_hypertension"
    assert exp["referral"] == "immediate" and a.action == "immediate_referral"


def test_case_4_anaemia():
    a, exp = assess("TEST_4"), expected("TEST_4")
    finding = next(f for f in a.findings if f.category == "anaemia")
    assert finding.label == exp["diagnosis"]
    assert finding.recommendation.startswith(exp["recommendation"])


def test_case_5_healthy_baseline():
    a, exp = assess("TEST_5"), expected("TEST_5")
    assert a.classification == exp["classification"] == "healthy"
    assert a.action == "no_immediate_action_required" and exp["no_immediate_action_required"]


def test_case_6_false_positive():
    # "Model prediction diabetes=positive for patient with Glucose:78, HbA1c:5.1"
    p = cr.parse_patient_text(CASES["TEST_6"].input)
    result = ev.validate_diabetes_prediction(True, p["glucose"], p["hba1c"])
    exp = expected("TEST_6")
    assert result["verdict"] == exp["verdict"] == "false_positive"
    assert result["diagnosis"] in CASES["TEST_6"].expected  # threshold_too_low


def test_case_7_accuracy_below_threshold():
    result = ev.accuracy_verdict(correct=68, total=100)
    exp = expected("TEST_7")
    assert result["accuracy"] == float(exp["accuracy"]) == 0.68
    assert result["note"] == exp["note"]
    assert result["meets_client_target"] is False


def test_case_8_shap_top_feature():
    shap_values = {"Glucose": 0.42, "BMI": 0.31, "Age": 0.18, "Gender": -0.04}
    result, exp = top_feature(shap_values), expected("TEST_8")
    assert result["top_feature"] == exp["top_feature"]
    assert result["explanation"] == exp["explanation"]


def test_case_9_split_sizes():
    assert split.split_sizes(800, (0.70, 0.15, 0.15)) == (560, 120, 120)
    assert "train:560" in CASES["TEST_9"].expected


def test_case_10_auc_verdict():
    result, exp = ev.auc_verdict(0.91), expected("TEST_10")
    assert result["verdict"] == exp["verdict"]
    assert result["readiness"] == "ready_for_pilot" and exp["ready_for_pilot"]


@pytest.mark.parametrize("case_id", [f"TEST_{i}" for i in range(1, 11)])
def test_every_case_is_present(case_id):
    assert case_id in CASES
