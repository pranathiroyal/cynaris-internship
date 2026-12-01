# Baseline Report — Week 3

**Reproduce:** `python scripts/download_data.py && python scripts/train_baseline.py`
**Raw numbers:** [`baseline_metrics.json`](baseline_metrics.json) · confusion matrices: `confusion_*_baseline.csv`
**Seed:** 42 · **Split:** stratified 70 / 15 / 15 · **Model selection:** validation macro-F1 (the test set is used once)

## 1. Pipeline built this milestone

```
download_data.py ─► ingest (schema checks) ─► preprocess ─► dedupe ─► stratified split ─► baselines ─► metrics / report
                                                   │
                                     clinical_rules.py (guideline red flags, runs alongside the model)
```

| Step | Symptom dataset (public) | Clinical dataset (client) |
|------|--------------------------|---------------------------|
| Ingest + validate | 0/1 flags only, label not null | Columns, nulls, binary flags, physiological ranges, unique IDs |
| Clean | Drop empty column. Merge `fluid_overload`/`fluid_overload.1`. Fix 3 symptom names and 5 disease names | Drop `Patient_ID`, encode gender |
| De-duplicate | **4,920 → 304 unique rows** | 0 duplicates |
| Features | 131 binary symptoms | 14 (7 symptoms + 7 vitals/labs). **Gender excluded**, see §4 |
| Split | 212 / 46 / 46 | 560 / 120 / 120 |

## 2. Symptom model — 41 diseases (meets the 25+ requirement)

| Model | Val acc | Test acc | Test macro-F1 | Test top-3 | Test AUC | CV5 acc (all 304) |
|-------|--------:|---------:|--------------:|-----------:|---------:|------------------:|
| Majority class (floor) | 0.022 | 0.043 | 0.002 | 0.087 | 0.500 | 0.033 |
| **Logistic Regression** ✅ | **1.000** | **0.978** | **0.971** | **1.000** | **1.000** | **0.993 ± 0.008** |
| Decision Tree | 0.739 | 0.761 | 0.721 | 0.783 | 0.869 | 0.618 ± 0.055 |

**Selected baseline:** Logistic Regression. The only test error is Hepatitis C predicted as Hepatitis D; the two have very similar symptom profiles.

### Why the near-perfect score is not the whole story
1. **Data leakage in the original dataset.** 41 of the 42 rows in the provided `Testing.csv` also appear in the training file. Scoring on that file gives an inflated 0.976. Many public projects report "100% accuracy" this way. We de-duplicate first and split only the 304 unique profiles.
2. **The data is close to rule-based.** Each disease has a fixed set of textbook symptoms, so a linear model separates them almost perfectly.
3. **Robustness test (real patients report incomplete symptoms).** We randomly removed symptoms from the test rows:

| Symptoms removed | LR accuracy | LR top-3 | DT accuracy |
|------------------|-----------:|---------:|------------:|
| 0 % | 0.978 | 1.000 | 0.761 |
| 30 % | 0.957 | 1.000 | 0.587 |
| 50 % | **0.804** | **0.891** | 0.435 |

→ With half the symptoms missing, LR still clears the 0.80 target, and top-3 accuracy stays high. That supports showing a **top-3 differential** in the UI. The single Decision Tree is fragile, and its depth-first splits break when a key symptom is missing. **Week 6 benchmark: 50%-dropout accuracy.**

## 3. Clinical model — 8 diagnoses with vitals

| Model | Val acc | Test acc | Test macro-F1 | Test top-3 | Test AUC | CV5 acc (all 800) |
|-------|--------:|---------:|--------------:|-----------:|---------:|------------------:|
| Majority class (floor) | 0.125 | 0.125 | 0.028 | 0.375 | 0.500 | 0.125 |
| **Logistic Regression** ✅ | **0.725** | **0.742** | **0.743** | **0.925** | **0.931** | **0.749 ± 0.033** |
| Decision Tree | 0.600 | 0.633 | 0.636 | 0.633 | 0.790 | 0.640 ± 0.025 |

**Per-class test recall (LR):** Pneumonia 1.00 · Type2Diabetes 1.00 · Influenza 0.80 · Anaemia / Gastroenteritis / Healthy / Hypertension 0.67 · **Migraine 0.47**

**Most common confusions:** Healthy ↔ Migraine, Hypertension → Healthy, Migraine → Gastroenteritis. This matches the Week 1 audit: Migraine and Healthy differ mainly by Fatigue, and Migraine rows rarely have headache.

**Strongest features (mean |coef|):** Glucose 0.15 · Nausea 0.13 · SpO2 0.11 · Fatigue 0.09 · Headache 0.09 · Chest pain 0.08

**Status vs target:** 0.742 is **below the 0.80 client target** and the 0.85 medical threshold. That's expected for a linear baseline on this data. Week 6 will try non-linear ensembles (RF / GBM) with tuned hyperparameters. Glucose and SpO2 work as threshold-type features, which tree ensembles should handle better.

## 4. Critical finding — gender leaks the label

Every diagnosis in the client data occurs in **one gender only** (8/8 classes):

| Female only | Male only |
|-------------|-----------|
| Gastroenteritis, Healthy, Influenza, Type2Diabetes | Anaemia, Hypertension, Migraine, Pneumonia |

With `Gender` as an input, LR reaches 0.854 CV accuracy, and gender becomes its **#1 feature** (23% of weight). A model like that would say a woman with SpO2 88 and a fever **can't have pneumonia**. That's clinically wrong and unfair.
**Decision:** gender is excluded from model inputs (`config.CLINICAL_EXCLUDED_FEATURES`) and kept only for the bias audit. We report the lower 0.749 instead of an inflated 0.854.

### Bias audit (5-fold out-of-fold predictions, all 800 patients)

| Group | n | Accuracy | Gap vs overall |
|-------|--:|---------:|---------------:|
| Female | 400 | 0.797 | +0.049 |
| Male | 400 | 0.700 | −0.049 |
| Age 18–35 | 246 | 0.752 | +0.003 |
| Age 36–55 | 269 | 0.740 | −0.009 |
| Age 56–75 | 285 | 0.754 | +0.005 |

- **Age:** no meaningful gap (≤ 1 pt).
- **Gender:** the model never sees gender, so the 9.7-pt gap comes from the **classes** each gender has in this dataset. The hardest classes (Migraine, Hypertension, Anaemia) are all male. It's a dataset composition problem, not the model treating genders differently. It still fails our "gap ≤ 5 pts" target, and it will be flagged in the model card. A real deployment needs data where every disease appears in both genders.

## 5. Clinical rules layer

`models/clinical_rules.py` encodes ACC/AHA 2017 BP staging, ADA glycaemic thresholds, WHO anaemia cut-offs and SpO2 red flags. It always runs and escalates the triage action regardless of the model's output. It covers what the client data can't teach a model: no BP above 130, no HbA1c above 5.5, no haemoglobin column.

## 6. Acceptance test cases

All **10/10 client test cases** are automated in `tests/test_acceptance_cases.py` and pass. Each test reads its input from `aiml_healthcare_test_cases.txt`.

| Test | Result | Via |
|------|--------|-----|
| 1 Pneumonia triage | `pneumonia_risk_high`, `refer_specialist` ✅ | rules |
| 2 Diabetes screening | `type2_diabetes_likely` ✅ (confidence 0.87 will come from the model in W9) | rules |
| 3 Hypertension | `stage2_hypertension`, immediate referral ✅ | rules |
| 4 Anaemia | `iron_deficiency_anaemia`, iron supplementation ✅ | rules |
| 5 Healthy | `healthy`, no action ✅ | rules |
| 6 False positive | `false_positive`, `threshold_too_low` ✅ | evaluate |
| 7 Accuracy 68/100 | 0.68, below 0.85 threshold ✅ | evaluate |
| 8 SHAP top feature | Glucose ✅ | explain |
| 9 Split | 560 / 120 / 120 ✅ | split |
| 10 AUC 0.91 | excellent, ready for pilot ✅ | evaluate |

Total suite: **62 tests passing**.

## 7. Intent router (free-text queries)

TF-IDF (1–2-grams) + LR on 40 unique samples, 6 intents: **5-fold CV accuracy 0.600 ± 0.094**. That's too little data to be reliable. In the UI it will only suggest a category, never decide one. Week 6 option: map intents onto the symptom vocabulary, or add more labelled samples.

## 8. Benchmarks for Week 6

| Model | Metric to beat | Baseline |
|-------|---------------|---------:|
| Symptom | Test accuracy at 50% symptom dropout | 0.804 |
| Symptom | Top-3 at 50% dropout | 0.891 |
| Clinical | Test accuracy (no gender) | 0.742 (target ≥ 0.80) |
| Clinical | Migraine recall | 0.47 |
| Clinical | Gender accuracy gap | 9.7 pts (target ≤ 5) |
