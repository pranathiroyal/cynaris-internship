"""Guideline-based clinical rules used as a safety / triage layer next to the ML model.

Why: the client dataset's vitals do not reflect clinical definitions (max BP 130,
max HbA1c 5.5 - see docs/data_audit.md), so the model cannot learn e.g. stage-2
hypertension. These rules encode published thresholds and always run, so red flags
are escalated no matter what the model predicts.

Thresholds
----------
Blood pressure (ACC/AHA 2017, mmHg)
    normal < 120 and < 80 | elevated 120-129 and < 80 | stage 1: 130-139 or 80-89
    stage 2: >= 140 or >= 90 | hypertensive crisis: > 180 or > 120
Glycaemia (ADA Standards of Care)
    diabetes: HbA1c >= 6.5 % or fasting glucose >= 126 mg/dL
    prediabetes: HbA1c 5.7-6.4 % or fasting glucose 100-125 mg/dL
Anaemia (WHO, non-pregnant adults, g/dL)
    anaemia: Hb < 12 (women) / < 13 (men); severe < 8, moderate < 11, else mild
Hypoxaemia
    SpO2 < 94 % is a red flag; < 90 % is an emergency.

These are screening rules, not diagnoses: every output says what to confirm.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Ordered from least to most urgent.
ACTION_LEVELS = [
    "no_immediate_action_required",
    "routine_follow_up",
    "refer_specialist",
    "immediate_referral",
    "emergency",
]


@dataclass(frozen=True)
class Finding:
    category: str  # e.g. "hypertension"
    label: str  # e.g. "stage2_hypertension"
    action: str  # one of ACTION_LEVELS
    reason: str  # human-readable evidence
    recommendation: str | None = None


@dataclass
class Assessment:
    findings: list[Finding] = field(default_factory=list)

    @property
    def action(self) -> str:
        if not self.findings:
            return ACTION_LEVELS[0]
        return max((f.action for f in self.findings), key=ACTION_LEVELS.index)

    @property
    def classification(self) -> str:
        return "healthy" if not self.findings else self.findings[0].label

    def labels(self) -> list[str]:
        return [f.label for f in self.findings]


# ── Parsing free-form vitals strings ("Age:45 Fever:1 BP:128/82, No cough") ──
_KEY_ALIASES = {
    "age": "age",
    "gender": "gender",
    "sex": "gender",
    "spo2": "spo2",
    "bmi": "bmi",
    "bp": "bp",
    "bp_systolic": "bp_systolic",
    "bp_diastolic": "bp_diastolic",
    "glucose": "glucose",
    "glucose_mg_dl": "glucose",
    "hba1c": "hba1c",
    "haemoglobin": "haemoglobin",
    "hemoglobin": "haemoglobin",
    "hb": "haemoglobin",
}
_TOKEN = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*:\s*([0-9.]+(?:/[0-9.]+)?|[A-Za-z]+)")
_NEGATION = re.compile(r"\bno\s+([a-z_]+)", re.IGNORECASE)


def parse_patient_text(text: str) -> dict:
    """Parse a 'Key:value' vitals string into a normalised patient dict.

    >>> parse_patient_text("Age:45 Fever:1 BP:128/82, No cough")["bp_systolic"]
    128.0
    """
    patient: dict = {}
    for key, value in _TOKEN.findall(text):
        k = _KEY_ALIASES.get(key.lower(), key.lower())
        if k == "bp":
            sys_bp, dia_bp = value.split("/")
            patient["bp_systolic"], patient["bp_diastolic"] = float(sys_bp), float(dia_bp)
        elif k == "gender":
            patient["gender"] = value.upper()[0]
        else:
            try:
                num = float(value)
            except ValueError:
                continue
            patient[k] = int(num) if num in (0.0, 1.0) and k not in _KEY_ALIASES else num
    for symptom in _NEGATION.findall(text):
        patient[symptom.lower()] = 0
    return patient


# ── Individual rules ─────────────────────────────────────────────────────
def classify_bp(systolic: float, diastolic: float) -> str:
    if systolic > 180 or diastolic > 120:
        return "hypertensive_crisis"
    if systolic >= 140 or diastolic >= 90:
        return "stage2_hypertension"
    if systolic >= 130 or diastolic >= 80:
        return "stage1_hypertension"
    if systolic >= 120:
        return "elevated"
    return "normal"


def classify_glycaemia(glucose: float | None = None, hba1c: float | None = None) -> str:
    if (hba1c is not None and hba1c >= 6.5) or (glucose is not None and glucose >= 126):
        return "type2_diabetes_likely"
    if (hba1c is not None and hba1c >= 5.7) or (glucose is not None and glucose >= 100):
        return "prediabetes"
    return "normal"


def classify_anaemia(haemoglobin: float, gender: str | None) -> str | None:
    threshold = 13.0 if (gender or "").upper().startswith("M") else 12.0
    if haemoglobin >= threshold:
        return None
    if haemoglobin < 8:
        return "severe"
    if haemoglobin < 11:
        return "moderate"
    return "mild"


def pneumonia_risk(p: dict) -> str:
    spo2 = p.get("spo2")
    resp = p.get("cough", 0) or p.get("breathlessness", 0)
    if spo2 is not None and spo2 < 94 and p.get("fever", 0) and resp:
        return "high"
    if (spo2 is not None and spo2 < 94) or (p.get("fever", 0) and p.get("cough", 0) and p.get("breathlessness", 0)):
        return "moderate"
    return "low"


# ── Combined assessment ──────────────────────────────────────────────────
def assess(p: dict) -> Assessment:
    """Run all rules on a patient dict (keys as produced by ``parse_patient_text``)."""
    a = Assessment()

    risk = pneumonia_risk(p)
    spo2 = p.get("spo2")
    if risk != "low":
        action = (
            "emergency"
            if spo2 is not None and spo2 < 90
            else ("refer_specialist" if risk == "high" else "routine_follow_up")
        )
        a.findings.append(
            Finding(
                "respiratory",
                f"pneumonia_risk_{risk}",
                action,
                f"SpO2={spo2}, fever={p.get('fever', 0)}, cough={p.get('cough', 0)}, "
                f"breathlessness={p.get('breathlessness', 0)}",
                "Chest X-ray and clinical exam to confirm",
            )
        )

    if "bp_systolic" in p and "bp_diastolic" in p:
        stage = classify_bp(p["bp_systolic"], p["bp_diastolic"])
        actions = {
            "stage1_hypertension": "routine_follow_up",
            "stage2_hypertension": "immediate_referral",
            "hypertensive_crisis": "emergency",
        }
        if stage in actions:
            a.findings.append(
                Finding(
                    "hypertension",
                    stage,
                    actions[stage],
                    f"BP {p['bp_systolic']:.0f}/{p['bp_diastolic']:.0f} mmHg",
                    "Repeat measurement on 2+ occasions to confirm",
                )
            )

    if "glucose" in p or "hba1c" in p:
        g = classify_glycaemia(p.get("glucose"), p.get("hba1c"))
        if g != "normal":
            a.findings.append(
                Finding(
                    "diabetes",
                    g,
                    "refer_specialist" if g == "type2_diabetes_likely" else "routine_follow_up",
                    f"glucose={p.get('glucose')}, HbA1c={p.get('hba1c')}",
                    "Confirm with repeat fasting glucose / HbA1c",
                )
            )

    if "haemoglobin" in p:
        severity = classify_anaemia(p["haemoglobin"], p.get("gender"))
        if severity:
            a.findings.append(
                Finding(
                    "anaemia",
                    "iron_deficiency_anaemia",
                    "immediate_referral" if severity == "severe" else "routine_follow_up",
                    f"Hb={p['haemoglobin']} g/dL ({severity})",
                    "iron_supplementation (confirm iron deficiency with ferritin / MCV)",
                )
            )

    return a


# ── Red-flag symptoms (symptom checker) ──────────────────────────────────
# Any of these escalates to "emergency" whatever the model predicts.
RED_FLAG_SYMPTOMS = {
    "coma": "Reduced consciousness",
    "altered_sensorium": "Altered mental state",
    "slurred_speech": "Possible stroke (slurred speech)",
    "weakness_of_one_body_side": "Possible stroke (one-sided weakness)",
    "stomach_bleeding": "Gastro-intestinal bleeding",
    "blood_in_sputum": "Coughing up blood",
    "acute_liver_failure": "Acute liver failure",
}
# Combinations that are red flags together but not alone.
RED_FLAG_COMBINATIONS = [
    ({"chest_pain", "breathlessness"}, "Chest pain with breathlessness (cardiac / respiratory emergency)"),
    ({"high_fever", "stiff_neck"}, "High fever with stiff neck (possible meningitis)"),
]


def assess_symptoms(symptoms: list[str]) -> Assessment:
    """Red-flag check for the symptom checker (symptom names already normalised)."""
    present = set(symptoms)
    a = Assessment()
    for s in sorted(present & RED_FLAG_SYMPTOMS.keys()):
        a.findings.append(Finding("red_flag", s, "emergency", RED_FLAG_SYMPTOMS[s], "Seek emergency care immediately"))
    for combo, reason in RED_FLAG_COMBINATIONS:
        if combo <= present:
            a.findings.append(
                Finding("red_flag", "+".join(sorted(combo)), "emergency", reason, "Seek emergency care immediately")
            )
    return a
