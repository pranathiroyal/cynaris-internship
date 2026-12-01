"""Central project configuration: paths, schema and experiment constants."""

from __future__ import annotations

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

CLINICAL_CSV = RAW_DIR / "aiml_healthcare_symptoms.csv"
INTENTS_JSON = RAW_DIR / "aiml_labelled_samples.json"
TEST_CASES_TXT = RAW_DIR / "aiml_healthcare_test_cases.txt"
# Public 41-disease dataset (Kaggle: kaushil268/disease-prediction-using-machine-learning).
# Added in Week 3, see README "Data sources".
SYMPTOM_TRAIN_CSV = RAW_DIR / "symptom_disease" / "Training.csv"
SYMPTOM_TEST_CSV = RAW_DIR / "symptom_disease" / "Testing.csv"
SYMPTOM_TARGET_COL = "prognosis"

# Spelling fixes for disease labels in the public dataset (display quality).
DISEASE_NAME_FIXES = {
    "(vertigo) Paroymsal  Positional Vertigo": "Paroxysmal Positional Vertigo",
    "Dimorphic hemmorhoids(piles)": "Haemorrhoids (piles)",
    "Osteoarthristis": "Osteoarthritis",
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "hepatitis A": "Hepatitis A",
}

MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACT_DIR = PROJECT_ROOT / "mlruns"
FIGURES_DIR = REPORTS_DIR / "figures"

# Week 6 winners (reports/experiment_report.md). Used by train_final_models()
# to rebuild serving models quickly without re-running every experiment.
SELECTED_SYMPTOM_MODEL = (
    "random_forest",
    {
        "n_estimators": 300,
        "max_features": "sqrt",
        "min_samples_leaf": 1,
        "max_samples": 0.7,
        "class_weight": "balanced",
    },
)
SELECTED_CLINICAL_MODEL = ("random_forest", {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 3})

# Serving models live under MODELS_DIR/{symptom,clinical}; override with env var.
MODEL_DIR_SYMPTOM = PROJECT_ROOT / "models" / "symptom"
MODEL_DIR_CLINICAL = PROJECT_ROOT / "models" / "clinical"

# ── Reproducibility & splitting ──────────────────────────────────────────
RANDOM_STATE = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test

# ── Clinical dataset schema ──────────────────────────────────────────────
ID_COL = "Patient_ID"
TARGET_COL = "Diagnosis"
SYMPTOM_COLS = [
    "Fever",
    "Cough",
    "Fatigue",
    "Breathlessness",
    "Chest_Pain",
    "Nausea",
    "Headache",
]
NUMERIC_COLS = [
    "Age",
    "BMI",
    "BP_Systolic",
    "BP_Diastolic",
    "SpO2",
    "Glucose_mg_dL",
    "HbA1c",
]
CATEGORICAL_COLS = ["Gender"]
FEATURE_COLS = ["Age", "Gender", *SYMPTOM_COLS, *NUMERIC_COLS[1:]]

# Gender is a perfect proxy for the label group in the client data (every
# diagnosis occurs in only one gender - see docs/data_audit.md), so a model
# using it learns "women cannot have pneumonia". It is excluded from model
# inputs and kept only for the bias audit.
CLINICAL_EXCLUDED_FEATURES = ["Gender_M"]

# Plausible physiological ranges for validation (inclusive). Values outside
# these are treated as data-entry errors, not as unusual patients.
VALID_RANGES = {
    "Age": (0, 120),
    "BMI": (10, 70),
    "BP_Systolic": (60, 260),
    "BP_Diastolic": (30, 160),
    "SpO2": (50, 100),
    "Glucose_mg_dL": (20, 600),
    "HbA1c": (3.0, 20.0),
}
VALID_GENDERS = {"M", "F"}

# ── Evaluation thresholds (see docs/architecture.md §4) ──────────────────
CLIENT_MIN_ACCURACY = 0.80
MEDICAL_ACCEPTABLE_ACCURACY = 0.85
