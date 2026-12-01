# Data Audit — Week 1

Audit of the three provided data packs (`data/raw/`). You can reproduce the numbers with `python scripts/run_pipeline.py --audit`.

## 1. `aiml_healthcare_symptoms.csv` — clinical dataset

**Shape:** 800 rows × 17 columns (Patient_ID, 15 features, Diagnosis). **Missing values:** 0. **Duplicate rows:** 0.

| Feature group | Columns | Range observed |
|---------------|---------|----------------|
| Demographics | Age, Gender | Age 18–75. Gender 400 F / 400 M |
| Symptoms (binary) | Fever, Cough, Fatigue, Breathlessness, Chest_Pain, Nausea, Headache | 0/1 |
| Vitals | BMI, BP_Systolic, BP_Diastolic, SpO2 | BMI 17–35, BP 100–130 / 65–84, SpO2 88–99 |
| Labs | Glucose_mg_dL, HbA1c | Glucose 70–250, HbA1c 4.0–5.5 |

**Class balance:** 8 diagnoses × 100 rows each. The classes are perfectly balanced: Influenza, Hypertension, Type2Diabetes, Pneumonia, Healthy, Anaemia, Gastroenteritis, Migraine.

### Symptom prevalence by diagnosis (mean)

| Diagnosis | Fever | Cough | Fatigue | Breathless | Chest pain | Nausea | Headache | SpO2 | Glucose |
|-----------|------:|------:|--------:|-----------:|-----------:|-------:|---------:|-----:|--------:|
| Anaemia | 0.13 | 0.16 | 0.83 | 0.14 | 0.19 | 0.13 | 0.82 | 97.0 | 86 |
| Gastroenteritis | 0.10 | 0.15 | 0.79 | 0.13 | 0.16 | 0.91 | 0.15 | 96.8 | 85 |
| Healthy | 0.22 | 0.22 | 0.19 | 0.11 | 0.14 | 0.14 | 0.16 | 97.0 | 84 |
| Hypertension | 0.10 | 0.20 | 0.14 | 0.21 | 0.82 | 0.12 | 0.25 | 97.1 | 84 |
| Influenza | 0.86 | 0.88 | 0.87 | 0.12 | 0.19 | 0.82 | 0.90 | 97.3 | 83 |
| Migraine | 0.15 | 0.09 | 0.86 | 0.16 | 0.19 | 0.16 | 0.17 | 96.9 | 84 |
| Pneumonia | 0.85 | 0.77 | 0.87 | 0.85 | 0.88 | 0.22 | 0.10 | 90.6 | 86 |
| Type2Diabetes | 0.18 | 0.10 | 0.78 | 0.12 | 0.17 | 0.80 | 0.12 | 96.9 | 187 |

### Key findings (data quality and clinical validity)

1. **Only 8 diseases.** The client requires 25 or more, so this dataset alone can't meet the requirement. We add a public symptom dataset (see `research_review.md`).
2. **Hypertension labels are not explained by BP.** The highest systolic BP in the whole dataset is 130, and Hypertension patients average 115 mmHg, the same as every other class. The label is driven by **Chest_Pain** (0.82), not by blood pressure. A model trained on this data cannot classify real stage-2 hypertension (TEST_3: 158/98). That needs the clinical-rules layer.
3. **HbA1c never reaches diabetic range.** The maximum is 5.5%, while the ADA threshold for diabetes is 6.5%. Diabetes is identifiable **only through glucose**: all 100 Type2Diabetes rows have glucose ≥ 126 mg/dL, and no other row does.
4. **Pneumonia is the only class with low SpO2.** 82 of 100 Pneumonia rows have SpO2 < 94. No other class does. This is clinically plausible and a strong signal.
5. **Migraine patients mostly don't report headache** (0.17), but Anaemia patients do (0.82). This is clinically inverted, which suggests synthetic or noisy labels. Migraine and Healthy differ mainly on Fatigue, so we expect confusion between them.
6. **No haemoglobin column**, so the model can't detect Anaemia the way TEST_4 does (Hb 9.2 g/dL). Rules cover it when Hb is provided.
7. **Age and BMI are roughly uniform across classes**, so they are weak predictors.
8. **Gender perfectly separates the label groups** *(found in Week 3; Week 1 overall counts were 400/400 and hid this)*. Gastroenteritis, Healthy, Influenza and Type2Diabetes are 100% female. Anaemia, Hypertension, Migraine and Pneumonia are 100% male. A model using gender learns a spurious shortcut, so gender is **excluded from model features** and kept only for the bias audit. See `reports/baseline_report.md` §4.

**Conclusion:** the dataset is useful for building and testing the pipeline and for an 8-class vitals model. Its vitals don't match clinical definitions, though. We will (a) document this in the model card, (b) not claim clinical validity, and (c) use guideline-based rules for BP, glucose/HbA1c, Hb and SpO2 triage.

## 2. Public symptom dataset (Kaggle `kaushil268`, added Week 3)

Fetched with `scripts/download_data.py` into `data/raw/symptom_disease/` (git-ignored).

| Check | Result |
|-------|--------|
| Raw shape | `Training.csv` 4,920 × 134 · `Testing.csv` 42 × 133 |
| Diseases | **41**, between 5 and 10 unique profiles each after de-duplication |
| Duplicates | **4,616 of 4,920 rows are exact duplicates → 304 unique profiles** |
| Test leakage | **41 of 42** `Testing.csv` rows also appear in training |
| Conflicting labels | 0 (no identical symptom profile with two different diseases) |
| Symptoms per row | 3–17 (median 7) |
| Column issues | Empty `Unnamed: 133`. `fluid_overload` is all zeros and the real data is in `fluid_overload.1`. Stray spaces in `spotting_ urination`, `foul_smell_of urine`, `dischromic _patches` |
| Label typos | `Osteoarthristis`, `Peptic ulcer diseae`, `Dimorphic hemmorhoids(piles)`, `(vertigo) Paroymsal  Positional Vertigo`, `hepatitis A` |

All of these are fixed in `preprocess.clean_symptom_dataset()`, which leaves 131 symptoms.

## 3. `aiml_labelled_samples.json` — text intents

- 42 samples, **6 intents × 7 each** (fever, malaria, diabetes, cold_flu, hypertension, general_query), plus a `confidence` field (0.73–0.98).
- **2 exact duplicate texts** ("what should I do if BP monitoring?", "what should I do if lab test booking?"). They will be de-duplicated, leaving 40 unique texts.
- Many samples are templated ("what should I do if …?"), so they don't vary much as language.
- **Use:** a lightweight free-text intent router (TF-IDF + Logistic Regression) for the Streamlit chat box. It routes a typed query to the right disease group or to general hospital FAQs. With this little data we'll report cross-validated accuracy and **not** claim it generalises.

## 4. `aiml_healthcare_test_cases.txt` — acceptance test cases

10 test cases in 6 categories (triage, screening, classification, validation, evaluation, explainability, split). Several use values **outside the training data range** (BP 158/98, HbA1c 7.2, Hb 9.2), which confirms we need the clinical-rules layer. The mapping to modules is in `architecture.md` §8. All 10 become automated `pytest` cases by Week 9.
