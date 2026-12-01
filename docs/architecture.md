# Architecture & Evaluation Design — Week 1

## 1. Problem framing

| Item | Decision |
|------|----------|
| Task | Multi-class classification: patient symptoms (+ vitals) → most likely disease |
| Output | Top-3 diseases with probabilities, SHAP explanation, triage flag |
| Users | Hospital front-desk / nurse triage staff, patients via self-check UI |
| Not in scope | Final diagnosis, prescribing, emergency decision-making |

## 2. System architecture

```mermaid
flowchart LR
    subgraph Data
      A1[Public symptom dataset<br/>132 symptoms · 41 diseases] --> I[ingest.py<br/>load + schema validate]
      A2[Client clinical CSV<br/>800 rows · 8 diagnoses] --> I
      A3[Labelled text samples<br/>JSON · 6 intents] --> I
    end
    I --> P[preprocess.py<br/>clean · dedupe · encode]
    P --> S[split.py<br/>stratified 70/15/15]
    S --> T[train.py<br/>baseline → RF/GBM]
    T -->|params, metrics,<br/>artifacts| M[(MLflow)]
    T --> R[(models/*.joblib)]
    R --> API[FastAPI<br/>/predict /explain /health]
    X[SHAP TreeExplainer] --> API
    TR[Clinical rules<br/>red-flag triage] --> API
    API --> UI[Streamlit UI]
```

### Components

| Layer | Module | Responsibility |
|-------|--------|----------------|
| Config | `src/disease_predictor/config.py` | Paths, random seed, split ratios, feature lists |
| Ingestion | `data/ingest.py` | Read raw files, enforce schema (columns, dtypes, value ranges) |
| Preprocessing | `data/preprocess.py` | Drop IDs, encode gender, normalise symptom names, de-duplicate |
| Splitting | `data/split.py` | Stratified train/val/test split (70/15/15) with fixed seed |
| Modelling | `models/train.py` | Baselines and primary models, MLflow logging |
| Evaluation | `models/evaluate.py` | Metrics in §4, confusion matrix, subgroup metrics |
| Explainability | `explain/shap_explainer.py` | Per-prediction SHAP values, top-N features |
| Clinical rules | `models/clinical_rules.py` | Guideline thresholds (BP staging, glucose/HbA1c, Hb, SpO2) for triage |
| Serving | `api/main.py` | FastAPI with Pydantic request/response schemas, OpenAPI docs |
| UI | `app/streamlit_app.py` | Symptom picker, vitals form, top-3 chart, SHAP bar chart |

## 3. Model architecture

Two models are trained, because the two datasets have different feature spaces:

| Model | Data | Features | Classes | Role |
|-------|------|----------|---------|------|
| **Symptom model** | Public Kaggle dataset | 132 binary symptoms | ~41 | Main symptom checker (meets 25+ diseases) |
| **Clinical model** | Client CSV | 7 binary symptoms + age, gender, BMI, BP, SpO2, glucose, HbA1c | 8 | Vitals-aware triage for hospital use |

Candidate algorithms for each model:

| Stage | Algorithm | Why |
|-------|-----------|-----|
| Baseline | Multinomial Logistic Regression | Simple, calibrated, interpretable coefficients |
| Baseline | Decision Tree (depth-limited) | Matches the reviewed literature, readable |
| Primary | Random Forest | Robust on sparse binary features, exact SHAP via TreeExplainer |
| Primary | Gradient Boosting (sklearn `HistGradientBoostingClassifier`) | Usually best on tabular data |

Hyperparameter search (Week 6), with at least 2 configs per model logged to MLflow:
- RF: `n_estimators ∈ {100, 300}`, `max_depth ∈ {None, 10}`, `min_samples_leaf ∈ {1, 3}`
- GBM: `learning_rate ∈ {0.05, 0.1}`, `max_depth ∈ {3, 6}`, `max_iter ∈ {200, 400}`

Model choice: highest **validation macro-F1**, then confirmed once on the untouched test set.

## 4. Evaluation metrics

| Metric | Target | Why |
|--------|--------|-----|
| Accuracy (top-1) | **≥ 0.80** (client acceptance) | Headline requirement |
| Macro-F1 | ≥ 0.80 | Treats every disease equally, not just common ones |
| Top-3 accuracy | ≥ 0.95 | The UI shows a top-3 differential |
| Per-class recall | ≥ 0.70 for each class | No disease is silently missed |
| ROC-AUC (one-vs-rest, macro) | ≥ 0.90 | Discrimination ability (TEST_10: ≥ 0.90 = "excellent") |
| Brier score / calibration curve | report | Probabilities shown to users must be meaningful |
| Subgroup accuracy (gender, age band) | gap ≤ 5 pts | Bias audit for the model card |
| API p95 latency at 50 concurrent requests | < 300 ms | Week 9 load test |

Medical threshold: models below **0.85 accuracy** are flagged "below acceptable medical threshold" in reports (TEST_7 convention). The client's minimum for acceptance stays 0.80.

## 5. Data split

- Stratified **70 / 15 / 15** train/val/test, `random_state=42`.
- For 800 rows: **560 / 120 / 120** (TEST_9).
- De-duplicate **before** splitting so the same symptom profile never appears in both train and test.

## 6. API contract (draft)

```
POST /predict/symptoms   {"symptoms": ["itching", "skin_rash", ...]}
POST /predict/clinical   {"age": 45, "gender": "M", "fever": 1, ..., "spo2": 93}
→ {
    "top_k": [{"disease": "Pneumonia", "probability": 0.81}, ...],
    "explanation": [{"feature": "SpO2", "shap_value": 0.42}, ...],
    "triage": {"level": "refer_specialist", "reasons": ["SpO2 < 94"]},
    "disclaimer": "Not a medical diagnosis..."
  }
GET  /health   GET /diseases   GET /symptoms
```

## 7. Risks found during Week 1 research

| Risk | Mitigation |
|------|-----------|
| Client CSV has only **8 diagnoses** (< 25 required) | Add the public 41-disease dataset |
| Client CSV labels don't match the vitals (see `data_audit.md`) | Document it, use clinical rules for vitals-based triage, don't overclaim |
| Duplicate rows in the public dataset inflate accuracy | De-duplicate before splitting, report on unique profiles. *W3: confirmed, 4,920 → 304 unique* |
| *W3:* Gender perfectly predicts label group in client data | Gender excluded from model features, used only in the bias audit |
| Test cases use values outside the training range (e.g. BP 158/98, Hb 9.2) | Clinical-rules layer handles out-of-range inputs, API warns about out-of-distribution input |
| Small datasets → unstable estimates | 5-fold stratified CV on top of the held-out test set |

## 8. Mapping of provided test cases

| Test | Category | Handled by |
|------|----------|-----------|
| TEST_1 | Pneumonia triage (SpO2 93 + fever, cough, breathlessness) | Clinical model + red-flag rule |
| TEST_2 | Diabetes screening (glucose 148, HbA1c 7.2) | Clinical rules (ADA: HbA1c ≥ 6.5) |
| TEST_3 | Hypertension stage 2 (158/98) | Clinical rules (ACC/AHA: ≥ 140/90) |
| TEST_4 | Anaemia (Hb 9.2, female) | Clinical rules (WHO: Hb < 12 g/dL for women) |
| TEST_5 | Healthy baseline | Clinical model + rules (no flags) |
| TEST_6 | False-positive check | `evaluate.py` validation helper |
| TEST_7 | Accuracy 68/100 | `evaluate.py` with threshold note |
| TEST_8 | SHAP top feature | `shap_explainer.top_feature()` |
| TEST_9 | 70/15/15 of 800 | `split.py` |
| TEST_10 | AUC 0.91 verdict | `evaluate.py` AUC interpretation |
