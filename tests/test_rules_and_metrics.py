"""Unit tests for clinical rules, evaluation metrics and symptom-data cleaning."""

import numpy as np
import pandas as pd
import pytest

from disease_predictor import config
from disease_predictor.data import preprocess
from disease_predictor.models import clinical_rules as cr
from disease_predictor.models import evaluate as ev
from disease_predictor.models import train


# ── Clinical rules: guideline boundaries ─────────────────────────────────
@pytest.mark.parametrize(
    "sys_bp, dia_bp, stage",
    [
        (118, 76, "normal"),
        (125, 78, "elevated"),
        (130, 70, "stage1_hypertension"),
        (120, 85, "stage1_hypertension"),
        (140, 70, "stage2_hypertension"),
        (135, 90, "stage2_hypertension"),
        (185, 100, "hypertensive_crisis"),
    ],
)
def test_bp_staging(sys_bp, dia_bp, stage):
    assert cr.classify_bp(sys_bp, dia_bp) == stage


@pytest.mark.parametrize(
    "glucose, hba1c, label",
    [
        (90, 5.2, "normal"),
        (110, None, "prediabetes"),
        (None, 5.9, "prediabetes"),
        (126, None, "type2_diabetes_likely"),
        (95, 6.5, "type2_diabetes_likely"),
    ],
)
def test_glycaemia(glucose, hba1c, label):
    assert cr.classify_glycaemia(glucose, hba1c) == label


@pytest.mark.parametrize(
    "hb, gender, severity",
    [
        (12.5, "F", None),
        (12.5, "M", "mild"),
        (10.0, "F", "moderate"),
        (7.5, "F", "severe"),
    ],
)
def test_anaemia_uses_gender_specific_threshold(hb, gender, severity):
    assert cr.classify_anaemia(hb, gender) == severity


def test_low_spo2_below_90_is_emergency():
    a = cr.assess({"spo2": 87, "fever": 1, "cough": 1})
    assert a.classification == "pneumonia_risk_high" and a.action == "emergency"


def test_most_urgent_action_wins():
    a = cr.assess({"bp_systolic": 132, "bp_diastolic": 70, "glucose": 150})
    assert set(a.labels()) == {"stage1_hypertension", "type2_diabetes_likely"}
    assert a.action == "refer_specialist"


def test_parser_handles_negation_units_and_gender():
    p = cr.parse_patient_text("Haemoglobin:9.2 g/dL, Fatigue:1, No fever, Gender:F")
    assert p == {"haemoglobin": 9.2, "fatigue": 1, "fever": 0, "gender": "F"}


# ── Evaluation ───────────────────────────────────────────────────────────
def test_classification_metrics_perfect_and_top3():
    classes = ["a", "b", "c", "d"]
    y = ["a", "b", "c", "d"]
    proba = np.eye(4) * 0.7 + 0.075
    m = ev.classification_metrics(y, y, proba, classes)
    assert m["accuracy"] == m["macro_f1"] == m["top3_accuracy"] == 1.0
    assert m["roc_auc_ovr_macro"] == 1.0 and m["min_class_recall"] == 1.0


def test_auc_bands():
    assert ev.auc_verdict(0.85)["verdict"] == "good_discrimination"
    assert ev.auc_verdict(0.55)["readiness"] == "not_ready"


def test_validate_prediction_false_negative():
    assert ev.validate_diabetes_prediction(False, 180, 7.0)["verdict"] == "false_negative"


def test_drop_symptoms_keeps_at_least_one():
    X = pd.DataFrame([[1, 1, 1, 1], [1, 0, 0, 0]], columns=list("abcd"))
    out = ev.drop_symptoms(X, frac=1.0)
    assert (out.sum(axis=1) == 1).all()
    assert ((out <= X).all()).all()  # never adds a symptom


def test_subgroup_metrics_gap():
    res = ev.subgroup_metrics(["a", "a", "b", "b"], ["a", "a", "b", "a"], pd.Series(["F", "F", "M", "M"]))
    assert dict(zip(res.group, res.accuracy, strict=True)) == {"F": 1.0, "M": 0.5}


# ── Symptom dataset cleaning (synthetic, no download needed) ─────────────
def test_clean_symptom_dataset_fixes_known_issues():
    raw = pd.DataFrame(
        {
            "itching": [1, 1, 0],
            "spotting_ urination": [0, 0, 1],
            "fluid_overload": [0, 0, 0],
            "fluid_overload.1": [0, 0, 1],
            "prognosis": ["Fungal infection", "Fungal infection", "hepatitis A "],
            "Unnamed: 133": [np.nan] * 3,
        }
    )
    out = preprocess.clean_symptom_dataset(raw)
    assert list(out.columns) == ["itching", "spotting_urination", "fluid_overload", "prognosis"]
    assert len(out) == 2  # exact duplicate removed
    assert out["fluid_overload"].tolist() == [0, 1]
    assert "Hepatitis A" in out["prognosis"].tolist()


def test_gender_excluded_from_clinical_features():
    assert "Gender_M" in config.CLINICAL_EXCLUDED_FEATURES


def test_save_and_load_model_roundtrip(tmp_path):
    X, y = pd.DataFrame({"f": [0, 1, 0, 1]}), ["a", "b", "a", "b"]
    model = train.train_baseline("logistic_regression", X, y)
    train.save_model(model, tmp_path, {"classes": ["a", "b"]})
    loaded, meta = train.load_model(tmp_path)
    assert meta["classes"] == ["a", "b"] and list(loaded.predict(X)) == y


# ── Real public dataset (skipped if not downloaded) ──────────────────────
@pytest.mark.skipif(not config.SYMPTOM_TRAIN_CSV.exists(), reason="run scripts/download_data.py")
def test_public_dataset_has_25_plus_diseases():
    from disease_predictor.data import ingest

    clean = preprocess.clean_symptom_dataset(ingest.load_symptom_dataset())
    assert clean[config.SYMPTOM_TARGET_COL].nunique() >= 25
    assert len(clean) == 304 and clean.shape[1] - 1 == 131
