# Experiment Report — Week 6: Core Model + Experimentation

**Reproduce:** `python scripts/run_experiments.py && python scripts/ceiling_analysis.py`
**Browse runs:** `mlflow ui --backend-store-uri sqlite:///mlflow.db` → experiments `disease-prediction-symptom` and `disease-prediction-clinical`
**Evidence files:** `experiments_{symptom,clinical}.csv` (one row per MLflow run) · `experiment_results.json` · `ceiling_analysis.json` · `figures/*.png` · `confusion_*_best.csv`

## 1. Method

| Item | Setting |
|------|---------|
| Model families | Logistic Regression, Random Forest, HistGradientBoosting (**8 configurations per dataset, ≥ 2 per family**) |
| Data split | Same stratified 70/15/15 split as the Week 3 baseline (seed 42) |
| Selection | **5-fold stratified CV on train+val.** The test set is never used to choose a model |
| Selection score: clinical | CV macro-F1 |
| Selection score: symptom | mean(CV macro-F1 on full input, CV macro-F1 with **50% of symptoms removed**). Clean accuracy is about 1.0 for most configs, so robustness to incomplete reports is what separates them |
| Final evaluation | Best config **and** the Week 3 baseline config (LR, C=1) refit on train+val, scored **once** on test |
| Tracking | MLflow (SQLite backend). Per run: params, CV/val metrics, train time, tags. A `FINAL-*` run per dataset also stores test metrics, the model, SHAP figure, comparison chart and confusion matrix |

## 2. Symptom model — 41 diseases

![Symptom configuration comparison](figures/experiments_symptom.png)

| Run | Configuration | Score | CV acc | CV acc @50% dropout | CV top-3 @50% | Train s |
|-----|---------------|------:|-------:|-------------------:|--------------:|--------:|
| **RF-3** ✅ | 300 trees, `max_features=sqrt`, `max_samples=0.7`, `class_weight=balanced` | **0.915** | 1.000 | **0.860** | 0.973 | 3.1 |
| RF-1 | 300 trees, `max_features=sqrt` | 0.912 | 1.000 | 0.849 | 0.981 | 3.2 |
| LR-3 | C = 10 | 0.894 | 0.996 | 0.829 | 0.957 | 0.2 |
| RF-2 | 500 trees, `max_features=0.3` | 0.881 | 1.000 | 0.802 | 0.930 | 5.0 |
| LR-1 | C = 0.1 | 0.874 | 0.996 | 0.798 | 0.923 | 0.4 |
| LR-2 | C = 1 (Week 3 baseline) | 0.872 | 0.996 | 0.795 | 0.930 | 0.3 |
| HGB-1 | lr 0.1, 100 iters, depth 3, leaf 1 | 0.582 | 0.803 | 0.504 | 0.612 | 7.0 |
| HGB-2 | lr 0.05, 200 iters, leaf 2, L2 1.0 | 0.478 | 0.698 | 0.423 | 0.523 | 16.2 |

### Test set (46 unseen symptom profiles, used once)

| Model | Accuracy | Macro-F1 | Top-3 | AUC | Acc @50% dropout* | Top-3 @50% dropout* |
|-------|---------:|---------:|------:|----:|------------------:|--------------------:|
| Week 3 baseline (LR, C=1) | 0.978 | 0.971 | 1.000 | 1.000 | 0.830 | 0.926 |
| **RF-3 (selected)** | **1.000** | **1.000** | **1.000** | **1.000** | **0.870** | **0.978** |

\* averaged over 5 random symptom-removal draws.

**Why RF-3 wins:** random feature subsets (`sqrt`) and bootstrap subsampling (`max_samples=0.7`) make trees use *different* symptoms for the same disease. When a patient doesn't report one key symptom, other trees still recognise the disease. RF-2 uses 30% of features per split, so its trees are more alike, and its robustness drops (0.802). **Gradient boosting fails here**: each of the 41 classes has only 5–10 unique training profiles, too few for boosted trees, which need many samples per leaf.

**Trade-off:** RF probabilities are less sharp than LR's (Brier 0.098 vs 0.040). The correct disease still ranks first, but at lower confidence. The UI will show the top-3 list, and we'll look at calibration in Week 9.

### SHAP: what drives the symptom model

![Symptom SHAP importance](figures/shap_global_symptom.png)

Top-3 SHAP features per disease (towards the true class) make clinical sense. Examples:

| Disease | Top SHAP features |
|---------|-------------------|
| Alcoholic hepatitis | swelling_of_stomach, distention_of_abdomen, history_of_alcohol_consumption |
| Allergy | shivering, watering_from_eyes, continuous_sneezing |
| Acne | pus_filled_pimples, scurring, skin_rash |
| Bronchial Asthma | family_history, mucoid_sputum, cough |

**Example explanation** (first test row, true class Hepatitis E): predicted **Hepatitis E, p = 0.83**. Drivers: stomach_bleeding +0.148, coma +0.135, acute_liver_failure +0.072, yellowing_of_eyes +0.061, abdominal_pain +0.039. All 41 diseases are listed in `experiment_results.json → shap_top3_per_class`.

## 3. Clinical model — 8 diagnoses (vitals, gender excluded)

![Clinical configuration comparison](figures/experiments_clinical.png)

| Run | Configuration | CV macro-F1 (score) | CV acc ± sd | CV top-3 | Val acc | Train s |
|-----|---------------|--------------------:|------------:|---------:|--------:|--------:|
| **RF-2** ✅ | 500 trees, `max_depth=8`, `min_samples_leaf=3` | **0.760** | **0.765 ± 0.029** | 0.949 | 0.717 | 4.2 |
| RF-3 | 500 trees, depth 12, leaf 2, `max_features=0.5` | 0.740 | 0.743 ± 0.029 | 0.935 | 0.708 | 4.3 |
| LR-1 | C = 0.1 | 0.735 | 0.737 ± 0.037 | 0.950 | 0.717 | 0.1 |
| HGB-3 | lr 0.03, 300 iters, depth 2, L2 0.5 | 0.731 | 0.732 ± 0.041 | 0.946 | 0.692 | 7.3 |
| LR-2 | C = 1 (Week 3 baseline) | 0.730 | 0.734 ± 0.031 | 0.944 | 0.725 | 0.1 |
| RF-1 | 300 trees, unlimited depth | 0.729 | 0.731 ± 0.045 | 0.938 | 0.717 | 2.7 |
| HGB-2 | lr 0.05, 300 iters, depth 4, L2 1.0 | 0.701 | 0.701 ± 0.025 | 0.928 | 0.667 | 8.5 |
| HGB-1 | lr 0.1, 200 iters, depth 3 | 0.692 | 0.696 ± 0.018 | 0.926 | 0.675 | 3.4 |

**Pattern:** more regularisation helps. The shallow, larger-leaf RF-2 beats the unlimited-depth RF-1 (+3.4 pts), and the slowest, shallowest boosting run HGB-3 beats the more aggressive ones. The labels are noisy, and the fully grown trees fit that noise.

### Test set (120 unseen patients, used once)

| Model | Accuracy | Macro-F1 | Top-3 | AUC | Min class recall |
|-------|---------:|---------:|------:|----:|-----------------:|
| Week 3 baseline (LR, C=1) | 0.750 | 0.748 | 0.925 | 0.933 | 0.467 (Migraine) |
| **RF-2 (selected)** | **0.758** | **0.761** | **0.942** | **0.937** | **0.533** (Migraine) |

Per-class test recall: Pneumonia 1.00 · Type2Diabetes 1.00 · Influenza 0.80 · Hypertension 0.73 · Anaemia / Gastroenteritis / Healthy 0.67 · Migraine 0.53.

### Why the clinical model can't reach 0.80: a data ceiling, not a model ceiling

1. **Every model family converges:** RF 0.765, LR 0.737, HGB 0.732, RBF-SVM 0.741, Gaussian Naive Bayes 0.736 (CV accuracy).
2. **Simulated best-possible accuracy (Bayes ceiling) = 0.776.** We fit each class's symptom rates and Glucose/SpO2 distributions, then sampled 20,000 synthetic patients per class and classified them with the *true* likelihoods (`scripts/ceiling_analysis.py`). No model can beat this if those distributions are right.

| Class | Ceiling | RF-2 test recall |
|-------|--------:|-----------------:|
| Pneumonia / Type2Diabetes | 0.98 | 1.00 |
| Influenza | 0.91 | 0.80 |
| Gastroenteritis | 0.82 | 0.67 |
| Hypertension | 0.72 | 0.73 |
| Anaemia | 0.65 | 0.67 |
| Migraine | 0.58 | 0.53 |
| Healthy | 0.57 | 0.67 |
| **Overall** | **0.776** | **0.758** |

RF-2's CV accuracy (0.765) is **≈ 99% of the ceiling**. Healthy, Migraine and Anaemia share nearly the same symptom profiles, and their vitals carry no signal. The only route to 0.85 on this data is the gender shortcut (0.854), which we rejected in Week 3.

**How we still meet the client's ≥ 80% criterion:** the 25+ disease symptom checker (the product's main model) scores 1.000 on clean input and 0.870 with half the symptoms missing. The clinical model is a secondary triage aid. It's paired with the guideline-based rules for Pneumonia, Diabetes, Hypertension and Anaemia, and it shows a **top-3 differential (top-3 accuracy 0.942)**.

### SHAP: what drives the clinical model

![Clinical SHAP importance](figures/shap_global_clinical.png)

| Class | Top SHAP drivers | Clinically sensible? |
|-------|------------------|----------------------|
| Pneumonia | SpO2, Chest_Pain, Breathlessness | ✅ |
| Type2Diabetes | Glucose, Nausea, Headache | ✅ (glucose) |
| Influenza | Fever, Cough, Headache | ✅ |
| Hypertension | Chest_Pain, Fatigue, Nausea | ⚠️ BP plays no role, because the data has no hypertensive BP (Week 1 audit) |
| Migraine | Headache (absence), Nausea, Glucose | ⚠️ follows the dataset's inverted headache pattern |

Age, BMI and HbA1c carry almost no weight (mean |SHAP| ≤ 0.005), as the audit predicted. SHAP confirms the data issues found in Weeks 1 and 3, which is good evidence that the explanations are faithful.

### Bias audit (5-fold out-of-fold predictions, all 800 patients)

| Group | Accuracy | Gap | Week 3 gap |
|-------|---------:|----:|-----------:|
| Female (n = 400) | 0.800 | +0.040 | +0.049 |
| Male (n = 400) | 0.720 | −0.040 | −0.049 |
| Age 18–35 | 0.781 | +0.021 | +0.003 |
| Age 36–55 | 0.729 | −0.031 | −0.009 |
| Age 56–75 | 0.772 | +0.012 | +0.005 |

The gender gap shrank from 9.7 to **8.0 points** but is still above the 5-point target. Gender isn't a model input. The gap comes from the three hardest classes (Migraine, Anaemia, Hypertension) being male-only in this dataset (see the baseline report §4). This will be reported as a limitation in the model card.

## 4. Selected configurations

| Model | Selected | Hyperparameters | Saved to |
|-------|----------|-----------------|----------|
| Symptom (41 diseases) | **RF-3** Random Forest | `n_estimators=300, max_features="sqrt", min_samples_leaf=1, max_samples=0.7, class_weight="balanced"` | `models/symptom/` |
| Clinical (8 diagnoses) | **RF-2** Random Forest | `n_estimators=500, max_depth=8, min_samples_leaf=3` | `models/clinical/` |

Both are refit on train+val. Their `metadata.json` records the features, classes, excluded features, the MLflow run each was selected from, and test metrics. The SHAP explainer for both is `TreeExplainer`. The values are in probability units, so they are easy to show in the UI.

## 5. Next (Week 9)

- Serve both models plus the clinical rules behind FastAPI (`/predict/symptoms`, `/predict/clinical`, SHAP top-5 in every response).
- Streamlit UI: symptom picker, top-3 chart, SHAP bar chart, triage banner.
- Integration tests and a 50-concurrent-request load test.
- Optionally calibrate the symptom RF's probabilities (isotonic / Platt) if displayed confidence matters.
