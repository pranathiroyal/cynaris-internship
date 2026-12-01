# API Reference

FastAPI service for the disease prediction & symptom checker. Every prediction comes with a **SHAP explanation** and **guideline-based triage**.

> ⚠️ Decision support only. Not a medical diagnosis. Always confirm with a qualified clinician.

| | |
|---|---|
| Base URL (local) | `http://127.0.0.1:8000` |
| Interactive docs | `/docs` (Swagger UI) · `/redoc` |
| Machine-readable spec | `/openapi.json` · snapshot in [`docs/openapi.json`](openapi.json) |
| Auth | None (intended for an internal hospital network; see "Production notes") |
| Content type | `application/json` |

## Running the API

```bash
python scripts/download_data.py      # once
python scripts/train_final.py        # builds models/ (or run scripts/run_experiments.py)
uvicorn disease_predictor.api.main:app --app-dir src --port 8000
```

| Env var | Default | Purpose |
|---------|---------|---------|
| `DISEASE_MODELS_DIR` | `models/` (repo root) | Folder holding `symptom/` and `clinical/` model artifacts |

Every response carries `X-Request-ID` (echoed back if you send one) and `X-Process-Time-ms` headers. Each request is logged as one structured line (request id, path, status, duration).

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness + models loaded |
| GET | `/model-info` | Model type, hyperparameters, test metrics, excluded features |
| GET | `/diseases` | Diseases each model can predict (41 + 8) |
| GET | `/symptoms` | The 131-symptom vocabulary for `/predict/symptoms` |
| POST | `/predict/symptoms` | Top-k diseases from a symptom list (**41 diseases**) |
| POST | `/predict/clinical` | Top-k diagnoses from symptoms + vitals (8 diagnoses) + rule triage |
| POST | `/triage` | Guideline rules only, from free text such as `"Age:45 SpO2:93 BP:128/82"` |

---

### `POST /predict/symptoms`

**Request**

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `symptoms` | list of strings, 1–40 | required | Names from `GET /symptoms`. Case, spaces and underscores are normalised (`"Skin Rash"` → `skin_rash`). Duplicates are ignored |
| `top_k` | int 1–10 | 3 | Diseases returned |
| `explain` | bool | true | Include SHAP explanation (adds ~40 ms) |

```json
{"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"], "top_k": 3}
```

**Response `200`** (real output)

```json
{
  "model": "symptom_checker_41_diseases",
  "predictions": [
    {"disease": "Fungal infection", "probability": 0.49},
    {"disease": "Drug Reaction", "probability": 0.1067},
    {"disease": "Acne", "probability": 0.0767}
  ],
  "explanation": {
    "explained_class": "Fungal infection",
    "method": "SHAP TreeExplainer",
    "units": "probability",
    "contributions": [
      {"feature": "nodal_skin_eruptions", "value": 1.0, "shap_value": 0.1085},
      {"feature": "itching", "value": 1.0, "shap_value": 0.046},
      {"feature": "skin_rash", "value": 1.0, "shap_value": 0.0247}
    ]
  },
  "triage": {"action": "no_immediate_action_required", "classification": "no_red_flags", "findings": []},
  "warnings": [],
  "recognised_symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"],
  "disclaimer": "Decision support only - not a medical diagnosis. Always confirm with a qualified clinician."
}
```

- `shap_value` is the change in the explained disease's probability caused by that symptom. Only symptoms the patient **has** are listed.
- **Red flags** (`coma`, `slurred_speech`, `weakness_of_one_body_side`, `blood_in_sputum`, `chest_pain` + `breathlessness`, `high_fever` + `stiff_neck`, …) set `triage.action = "emergency"`, whatever the prediction.
- **Warnings:** fewer than 3 symptoms, or a top probability below 0.30.

**Response `422`** for an unknown symptom, with spelling suggestions:

```json
{"detail": "Unknown symptom name(s). See GET /symptoms for the vocabulary.",
 "unknown": [{"input": "itchng", "suggestions": ["itching"]}]}
```

---

### `POST /predict/clinical`

**Request**

| Field | Type | Range | Notes |
|-------|------|-------|-------|
| `age` | int | 1–120 | required |
| `gender` | `"M"` \| `"F"` \| null | | **Used by the anaemia rule only, never by the model** (it leaks the label in the training data) |
| `fever`, `cough`, `fatigue`, `breathlessness`, `chest_pain`, `nausea`, `headache` | 0/1 | | default 0 |
| `bmi` | float | 10–70 | required |
| `bp_systolic` / `bp_diastolic` | float | 60–260 / 30–160 mmHg | required |
| `spo2` | float | 50–100 % | required |
| `glucose_mg_dl` | float | 20–600 | required |
| `hba1c` | float | 3–20 % | required |
| `haemoglobin` | float \| null | 2–25 g/dL | optional, rules only |
| `top_k` / `explain` | int 1–8 / bool | | 3 / true |

```json
{"age": 45, "gender": "M", "fever": 1, "cough": 1, "breathlessness": 1, "chest_pain": 1,
 "bmi": 26.0, "bp_systolic": 128, "bp_diastolic": 82, "spo2": 93, "glucose_mg_dl": 95, "hba1c": 5.2}
```

**Response `200`** (real output, client TEST_1)

```json
{
  "model": "clinical_vitals_8_diagnoses",
  "predictions": [
    {"disease": "Pneumonia", "probability": 0.9022},
    {"disease": "Hypertension", "probability": 0.0568},
    {"disease": "Healthy", "probability": 0.0217}
  ],
  "explanation": {
    "explained_class": "Pneumonia", "method": "SHAP TreeExplainer", "units": "probability",
    "contributions": [
      {"feature": "SpO2", "value": 93.0, "shap_value": 0.4655},
      {"feature": "Fever", "value": 1.0, "shap_value": 0.0893},
      {"feature": "Chest_Pain", "value": 1.0, "shap_value": 0.0747},
      {"feature": "Breathlessness", "value": 1.0, "shap_value": 0.0608},
      {"feature": "Cough", "value": 1.0, "shap_value": 0.0486}
    ]
  },
  "triage": {
    "action": "refer_specialist",
    "classification": "pneumonia_risk_high",
    "findings": [
      {"category": "respiratory", "label": "pneumonia_risk_high", "action": "refer_specialist",
       "reason": "SpO2=93.0, fever=1, cough=1, breathlessness=1",
       "recommendation": "Chest X-ray and clinical exam to confirm"},
      {"category": "hypertension", "label": "stage1_hypertension", "action": "routine_follow_up",
       "reason": "BP 128/82 mmHg", "recommendation": "Repeat measurement on 2+ occasions to confirm"}
    ]
  },
  "warnings": [],
  "disclaimer": "Decision support only - not a medical diagnosis. Always confirm with a qualified clinician."
}
```

**Warnings you may see**
- `"<feature>=<v> is outside the training range [lo, hi]"`: the input is outside what the model learned from (e.g. BP above 130). Trust the triage rules, not the model.
- `"Model predicts Healthy but guideline rules flagged: …"`: the rules override the model.

---

### `POST /triage`

Rules only, no ML model. Accepts the client's test-case format.

```json
{"text": "BP_systolic:158, BP_diastolic:98, Age:55, Headache:1"}
```
```json
{
  "parsed": {"bp_systolic": 158.0, "bp_diastolic": 98.0, "age": 55.0, "headache": 1},
  "triage": {
    "action": "immediate_referral",
    "classification": "stage2_hypertension",
    "findings": [{"category": "hypertension", "label": "stage2_hypertension", "action": "immediate_referral",
                  "reason": "BP 158/98 mmHg", "recommendation": "Repeat measurement on 2+ occasions to confirm"}]
  },
  "disclaimer": "..."
}
```

Supported keys: `Age`, `Gender`, `SpO2`, `BMI`, `BP` (`120/80`), `BP_systolic`, `BP_diastolic`, `Glucose`, `HbA1c`, `Haemoglobin`/`Hb`, any 0/1 symptom (`Fever:1`), and negations (`No fever`). Returns `422` if no `Key:value` pair is found.

## Triage actions (least → most urgent)

| `action` | Meaning |
|----------|---------|
| `no_immediate_action_required` | No rule fired |
| `routine_follow_up` | e.g. stage-1 hypertension, prediabetes, mild/moderate anaemia |
| `refer_specialist` | e.g. pneumonia risk high, diabetes likely |
| `immediate_referral` | e.g. stage-2 hypertension, severe anaemia |
| `emergency` | SpO2 < 90, hypertensive crisis (> 180/120), red-flag symptoms |

Thresholds come from ACC/AHA 2017 (BP), ADA (glucose/HbA1c), WHO (haemoglobin) and SpO2 < 94% (see `src/disease_predictor/models/clinical_rules.py`).

## Errors

| Status | When |
|--------|------|
| `422` | Validation failure (missing field, out-of-range value, `fever: 2`, empty symptom list) or unknown symptom (with suggestions) |
| `500` | Unexpected server error (logged with request id) |

## Performance (Windows laptop, i7-1165G7, 1 async worker)

| Endpoint | Single request p50 | At 50 concurrent: throughput |
|----------|-------------------:|-----------------------------:|
| `/predict/symptoms` + SHAP | 88 ms | 14 req/s |
| `/predict/symptoms` without SHAP | 11 ms | 118 req/s |
| `/predict/clinical` + SHAP | 27 ms | 79 req/s |

Full load-test write-up: [`reports/integration_report.md`](../reports/integration_report.md).

## Production notes

- Add authentication (API key or hospital SSO) and HTTPS termination at a reverse proxy before exposing the API outside the internal network.
- Requests may contain patient data. Logs record only request id, path, status and duration, never request bodies.
- Scale out CPU-bound SHAP with more worker processes on Linux (e.g. `gunicorn -k uvicorn.workers.UvicornWorker -w <cores>`).
