"""Pydantic request/response models. These generate the OpenAPI docs at /docs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DISCLAIMER = "Decision support only - not a medical diagnosis. Always confirm with a qualified clinician."

Flag = Literal[0, 1]


class SymptomRequest(BaseModel):
    symptoms: list[str] = Field(
        ...,
        min_length=1,
        max_length=40,
        description="Symptom names, e.g. 'itching' or 'Skin Rash' (normalised). See GET /symptoms.",
    )
    top_k: int = Field(3, ge=1, le=10, description="Number of diseases to return")
    explain: bool = Field(True, description="Include SHAP explanation for the top prediction")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"], "top_k": 3, "explain": True}]
        }
    )


class ClinicalRequest(BaseModel):
    age: int = Field(..., ge=1, le=120)
    gender: Literal["M", "F"] | None = Field(None, description="Used only by the anaemia rule, never by the model")
    fever: Flag = 0
    cough: Flag = 0
    fatigue: Flag = 0
    breathlessness: Flag = 0
    chest_pain: Flag = 0
    nausea: Flag = 0
    headache: Flag = 0
    bmi: float = Field(..., ge=10, le=70)
    bp_systolic: float = Field(..., ge=60, le=260, description="mmHg")
    bp_diastolic: float = Field(..., ge=30, le=160, description="mmHg")
    spo2: float = Field(..., ge=50, le=100, description="%")
    glucose_mg_dl: float = Field(..., ge=20, le=600)
    hba1c: float = Field(..., ge=3, le=20, description="%")
    haemoglobin: float | None = Field(None, ge=2, le=25, description="g/dL (optional, rules only)")
    top_k: int = Field(3, ge=1, le=8)
    explain: bool = True

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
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
            ]
        }
    )


class TriageRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Free-form 'Key:value' vitals, e.g. 'Age:45 Fever:1 SpO2:93 BP:128/82'",
    )


class DiseaseProbability(BaseModel):
    disease: str
    probability: float


class Contribution(BaseModel):
    feature: str
    value: float
    shap_value: float = Field(..., description="Positive = pushes towards the explained disease")


class Explanation(BaseModel):
    explained_class: str
    method: str = "SHAP TreeExplainer"
    units: str
    contributions: list[Contribution]


class FindingOut(BaseModel):
    category: str
    label: str
    action: str
    reason: str
    recommendation: str | None = None


class Triage(BaseModel):
    action: str = Field(..., description="Most urgent action across all findings")
    classification: str
    findings: list[FindingOut]


class PredictionResponse(BaseModel):
    model: str
    predictions: list[DiseaseProbability]
    explanation: Explanation | None = None
    triage: Triage
    warnings: list[str] = []
    recognised_symptoms: list[str] | None = None
    disclaimer: str = DISCLAIMER


class TriageResponse(BaseModel):
    parsed: dict
    triage: Triage
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    status: Literal["ok"]
    models_loaded: list[str]
    n_diseases: int
    version: str
