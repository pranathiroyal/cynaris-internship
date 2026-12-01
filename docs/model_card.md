# Model Card — Disease Prediction & Symptom Checker

Structure follows Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019). Every number below comes from a script in this repository and can be reproduced (see §12).

> ⚠️ **Decision support only.** These models do not diagnose. They rank possible conditions for trained staff to review. Guideline-based rules always run alongside the models and take precedence over them.

---

## 1. Model details

| | Symptom model | Clinical model |
|---|---|---|
| Purpose | Rank likely diseases from reported symptoms | Rank likely diagnoses from symptoms + vitals/labs |
| Algorithm | Random Forest (scikit-learn) | Random Forest (scikit-learn) |
| Hyperparameters | 300 trees, `max_features="sqrt"`, `max_samples=0.7`, `class_weight="balanced"`, `min_samples_leaf=1` | 500 trees, `max_depth=8`, `min_samples_leaf=3` |
| Selected from | 8 configurations (LR / RF / HistGB), MLflow run `RF-3` | 8 configurations, MLflow run `RF-2` |
| Inputs | 131 binary symptoms | Age, BMI, BP systolic/diastolic, SpO2, glucose, HbA1c + 7 binary symptoms (**14 features; gender excluded**) |
| Output | Probabilities for **41 diseases** | Probabilities for **8 diagnoses** |
| Explainability | SHAP `TreeExplainer`, per prediction, in probability units | same |
| Safety layer | Red-flag symptom rules → `emergency` | ACC/AHA BP, ADA glucose/HbA1c, WHO haemoglobin, SpO2 rules |
| Version / date | 0.1.0 · 2026-11-30 | 0.1.0 · 2026-11-30 |
| Developed by | Pranathi Royal, Cynaris AI/ML internship, for a Nagpur hospital chain (8 hospitals) | |
| Licence of code | Internship project. Public dataset licence per its Kaggle page | |

## 2. Intended use

- **Primary users:** front-desk, nursing and triage staff in the client's hospitals. Patients may use the symptom checker for self-check, with clear disclaimers.
- **Primary uses:**
  - Suggest a **top-3 differential** to guide which questions to ask next.
  - Flag **red-flag presentations** for escalation.
  - Show **why**, via SHAP, so staff can sanity-check the output.
- **Out of scope:**
  - Final diagnosis, prescribing, or deciding to *not* treat.
  - Emergencies (call emergency services).
  - Children, pregnancy, and any disease outside the 41 + 8 listed.
  - Use without clinician oversight.
  - Any population other than the training data's (see §10).

## 3. Factors

| Factor | Available? | How it's handled |
|--------|-----------|------------------|
| Gender | Clinical data only | **Excluded from model inputs** (it perfectly predicts the label group in the training data, see §8). Used only for the anaemia rule threshold and the bias audit |
| Age band | Clinical data only | Audited in three bands (18–35, 36–55, 56–75) |
| Symptom completeness | Both | Robustness tested with 50% of each patient's symptoms removed at random |
| Out-of-range vitals | Clinical | API warns when an input is outside the training range, and rules take over |

The public symptom dataset has **no demographic fields**, so the symptom model **cannot be audited** for age or gender bias.

## 4. Metrics

| Metric | Why |
|--------|-----|
| Accuracy (client target ≥ 0.80) | Headline acceptance criterion |
| Macro-F1 | Every disease counts equally |
| Top-3 accuracy | The UI shows a top-3 list |
| One-vs-rest ROC-AUC (macro) | Ranking quality |
| Minimum per-class recall | No disease silently missed |
| Accuracy with 50% of symptoms removed | Real patients report incomplete symptoms |
| Subgroup accuracy gap (target ≤ 5 pts) | Bias audit |
| Brier score | Probability quality |

**Model selection:** 5-fold stratified CV on train+val. The test set was used **once** per model, after selection.

## 5. Evaluation data

| | Symptom model | Clinical model |
|---|---|---|
| Test set | 46 unique symptom profiles (15%, stratified, seed 42) | 120 patients (15%, stratified, seed 42) |
| Leakage controls | De-duplicated **before** splitting (4,920 rows → 304 unique). The dataset's own `Testing.csv` was **not** used: 41/42 of its rows also appear in training | Gender removed (label proxy). No duplicate rows |

## 6. Training data

| | Symptom model | Clinical model |
|---|---|---|
| Source | Public Kaggle dataset `kaushil268/disease-prediction-using-machine-learning`, fetched from a GitHub mirror | Client data pack `aiml_healthcare_symptoms.csv` |
| Size used | 258 unique profiles (train+val) | 680 patients (train+val) |
| Classes | 41 diseases, 5–10 unique profiles each | 8 diagnoses × 100 (balanced) |
| Cleaning | Dropped an empty column, merged the duplicated `fluid_overload` column, fixed 3 symptom names and 5 disease-label typos | Schema/range validation, ID dropped |
| Known issues | Very likely synthetic/textbook: each disease has a fixed symptom set | Vitals don't match the labels clinically (Hypertension class max BP 130, HbA1c ≤ 5.5, no haemoglobin), each diagnosis is single-gender, Migraine rows mostly lack headache |

Details: [`docs/data_audit.md`](data_audit.md).

## 7. Quantitative analyses

### 7.1 Symptom model (41 diseases)

| | Accuracy | Macro-F1 | Top-3 | AUC | Brier |
|---|---:|---:|---:|---:|---:|
| **Test set** | **1.000** | 1.000 | 1.000 | 1.000 | 0.098 |
| Test set, 50% symptoms removed (mean of 5 draws) | **0.870** | n/a | 0.978 | n/a | n/a |
| Week 3 baseline (LR), same test set | 0.978 | 0.971 | 1.000 | 1.000 | 0.040 |
| Week 3 baseline (LR), 50% symptoms removed | 0.830 | n/a | 0.926 | n/a | n/a |
| 5-fold CV (train+val), clean / 50% removed | 1.000 / 0.860 | n/a | n/a | n/a | n/a |

### 7.2 Clinical model (8 diagnoses)

| | Accuracy | Macro-F1 | Top-3 | AUC | Min. class recall |
|---|---:|---:|---:|---:|---:|
| **Test set** | **0.758** | 0.761 | 0.942 | 0.937 | 0.533 (Migraine) |
| 5-fold CV (train+val) | 0.765 ± 0.029 | 0.760 | 0.949 | n/a | n/a |
| Week 3 baseline (LR) | 0.750 | 0.748 | 0.925 | 0.933 | 0.467 |
| **Estimated ceiling for this data** (simulated Bayes-optimal) | **0.776** | n/a | n/a | n/a | n/a |

Per-class test recall: Pneumonia 1.00 · Type2Diabetes 1.00 · Influenza 0.80 · Hypertension 0.73 · Anaemia 0.67 · Gastroenteritis 0.67 · Healthy 0.67 · Migraine 0.53.

**Why 0.758 is close to the maximum here:**
- Five different model families all land between 0.73 and 0.77 CV accuracy.
- A simulation from the fitted per-class distributions puts the best possible accuracy at about 0.776.
- Healthy, Migraine and Anaemia share almost identical symptom and vital profiles in this data.

See [`reports/experiment_report.md`](../reports/experiment_report.md) §3.

### 7.3 Explanation faithfulness (SHAP)

- Top SHAP drivers match medical knowledge where the data allows: Pneumonia → SpO2, chest pain, breathlessness. Type 2 diabetes → glucose. Influenza → fever, cough. Alcoholic hepatitis → history of alcohol consumption.
- SHAP also **exposes data flaws**: Hypertension is driven by chest pain, not BP, because the data has no hypertensive BP readings. That suggests the explanations reflect what the model actually learned.
- Local accuracy (base value + Σ SHAP = predicted probability) is checked by an automated test.

## 8. Bias audit

**Finding 1 — gender is a label leak.** In the client data, every diagnosis occurs in one gender only:
- Female only: Gastroenteritis, Healthy, Influenza, Type2Diabetes.
- Male only: Anaemia, Hypertension, Migraine, Pneumonia.

With gender as an input, accuracy would rise to 0.854, and gender would become the most important feature: the model would learn that women can't get pneumonia. **Mitigation:** gender is excluded from the model's inputs. An automated test confirms the API gives **identical predictions for M and F** with otherwise identical input.

**Finding 2 — remaining subgroup gaps** (clinical model, 5-fold out-of-fold predictions, all 800 patients):

| Group | n | Accuracy | Gap vs overall (0.760) | Target ≤ 5 pts |
|-------|--:|---------:|-----------------------:|:---:|
| Female | 400 | 0.800 | +4.0 | ✅ |
| Male | 400 | 0.720 | −4.0 | ✅ individually; **F–M gap 8.0 ✗** |
| Age 18–35 | 246 | 0.781 | +2.1 | ✅ |
| Age 36–55 | 269 | 0.729 | −3.1 | ✅ |
| Age 56–75 | 285 | 0.772 | +1.2 | ✅ |

The model never sees gender. The 8-point female/male gap comes entirely from **which diseases each gender has in this dataset**: the three hardest classes to separate (Migraine, Anaemia, Hypertension) are all male. It can only be fixed with data in which every disease appears in both genders. **Status: open limitation. Must be resolved before any clinical pilot.**

**Finding 3 — symptom model:** no demographic data, so no audit was possible. It must be validated on local patient data, with age and gender recorded, before deployment.

## 9. Ethical considerations

- **Patient safety:** wrong or missed suggestions can delay care. Mitigations:
  - Top-3 output instead of a single answer.
  - Red-flag and guideline rules that always run and override the model.
  - Low-confidence and out-of-range warnings.
  - An explicit warning when the model says "Healthy" but a rule fired.
  - A disclaimer on every response and page.
- **Automation bias:** staff may over-trust confident outputs. SHAP explanations are shown so users can check the reasoning, and the UI never shows a single label without alternatives.
- **Privacy:** the API stores nothing. Logs contain only request id, path, status and duration, never symptoms or vitals. HTTPS and authentication are required before exposing the API beyond a local network (see §11).
- **Fairness:** see §8. Gender was removed as a shortcut. The remaining gap comes from the dataset and is disclosed.
- **Provenance:** the public dataset's original collection method is undocumented and probably synthetic. Its probabilities aren't calibrated to real Indian patient prevalence.

## 10. Caveats and limitations

1. **Not clinically validated.** Neither dataset is real patient data from the client's hospitals. Reported accuracy says nothing about real-world accuracy.
2. **The symptom model's 100% test accuracy reflects a near-deterministic dataset.** The 87% with half the symptoms removed is the more realistic indicator, and still optimistic.
3. **The clinical model can't recognise conditions defined by vitals it never saw:** BP above 130, HbA1c above 5.5, any haemoglobin value. The guideline rules cover these, and the API warns on out-of-range inputs.
4. **The clinical model is below the 0.80 client target** (0.758), limited by the data (ceiling ≈ 0.776). The 0.80 criterion is met by the 41-disease symptom model.
5. **Probabilities aren't calibrated:** symptom RF Brier 0.098 vs 0.040 for LR. Treat them as a ranking, not a risk percentage.
6. **Coverage:** 41 + 8 conditions only. Anything else is forced into one of them; low-confidence warnings partly mitigate this.
7. **Free-text intent router** (40 samples, CV accuracy 0.60) is too weak to deploy and isn't served.
8. **Latency:** with SHAP, about 88 ms per request alone. Under 50 concurrent clients on a laptop, p95 is about 1.9 s for mixed traffic (see the integration report).

## 11. Deployment guide (summary)

Full guide: [`docs/deployment.md`](deployment.md).

| Option | Command |
|--------|---------|
| Local | `pip install -r requirements.txt` → `python scripts/download_data.py` → `python scripts/train_final.py` → `uvicorn disease_predictor.api.main:app --app-dir src` + `streamlit run src/disease_predictor/app/streamlit_app.py` |
| Docker | `docker compose up --build` (API :8000, UI :8501). Models are trained at build time |
| Streamlit Community Cloud | Main file `streamlit_app.py`. Models build on first start |

**Before any clinical pilot:**
1. Validate on local, de-identified patient data that includes demographics.
2. Re-run the bias audit.
3. Get clinical sign-off on the rule thresholds.
4. Add authentication and HTTPS.
5. Monitor (§11.1).

### 11.1 Monitoring and maintenance

| Monitor | Trigger |
|---------|---------|
| Share of low-confidence (< 0.30) predictions | Rising → input drift or unseen diseases |
| Share of out-of-range warnings | Rising → patient population differs from training |
| Rule–model disagreement (`Healthy` + fired rule) | Review cases weekly |
| p95 latency, error rate (`X-Process-Time-ms`, logs) | p95 > 2 s or errors > 0.1% |
| Retraining | When new labelled data arrives: re-run `run_experiments.py`, compare in MLflow, update this card |

## 12. Reproducibility

```bash
python scripts/download_data.py      # public dataset
python scripts/run_pipeline.py --audit
python scripts/train_baseline.py     # Week 3 numbers
python scripts/run_experiments.py    # Week 6 numbers, MLflow runs, SHAP figures, models/
python scripts/ceiling_analysis.py   # clinical ceiling
python scripts/load_test.py          # Week 9 numbers (API must be running)
pytest                               # 101 tests
```
Seed 42 everywhere. CI runs lint, tests on Python 3.11 and 3.12, an API smoke test, a mini load test and a Docker build on every push (`.github/workflows/ci.yml`).

## 13. References

1. Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019.
2. Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017.
3. Semigran et al., *Evaluation of symptom checkers for self diagnosis and triage*, BMJ 2015;351:h3480.
4. Grampurohit & Sagarnal, *Disease Prediction using Machine Learning Algorithms*, IEEE INCET 2020.
5. Whelton et al., *2017 ACC/AHA Guideline for High Blood Pressure in Adults*. ADA *Standards of Care in Diabetes*. WHO *Haemoglobin concentrations for the diagnosis of anaemia*.
