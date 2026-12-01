# Research Review — Week 1

Review of related papers, datasets and repositories, and what each one changes in our design.

| # | Source | Type | Main takeaway for this project |
|---|--------|------|-------------------------------|
| 1 | Grampurohit & Sagarnal, *Disease Prediction using Machine Learning Algorithms*, IEEE INCET 2020 (DOI 10.1109/INCET49848.2020.9154130) | Paper | Tree ensembles and Naive Bayes on binary symptom vectors work well. This is our baseline family. |
| 2 | Kaggle: `kaushil268/disease-prediction-using-machine-learning` | Public dataset | 132 binary symptoms and about 41 diseases. This is how we meet the **25+ diseases** requirement. |
| 3 | Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), NeurIPS 2017, plus repo `github.com/shap/shap` | Paper + repo | Shapley-value attributions that are consistent and add up locally. `TreeExplainer` gives exact, fast values for tree models. |
| 4 | Semigran et al., *Evaluation of symptom checkers for self diagnosis and triage: audit study*, BMJ 2015;351:h3480 | Paper | Commercial symptom checkers often get the diagnosis wrong. Showing **top-k** predictions with triage advice is safer than showing one answer. |
| 5 | Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019 | Paper | Gives the structure for our Week 12 model card: intended use, metrics, limitations and subgroup (bias) evaluation. |

---

## 1. Disease prediction from symptom vectors (Grampurohit & Sagarnal, 2020)

**What they did:** Turned each patient into a binary vector over a fixed list of symptoms (1 if present, 0 if not). Trained Decision Tree, Random Forest and Naive Bayes classifiers to predict one disease out of many.

**Findings relevant to us**
- Simple models already score very high on this kind of data. Symptom profiles are close to deterministic for each disease.
- Random Forest is a strong default: it handles hundreds of sparse binary features, needs no scaling and is robust to irrelevant symptoms.

**How we use it**
- **Baseline (Week 3):** Multinomial Logistic Regression plus a Decision Tree.
- **Primary model (Week 6):** Random Forest and Gradient Boosting, with at least two hyperparameter configurations each.

**Critical note:** Very high reported accuracies on this data usually come from duplicate rows shared between the train and test splits. We will **de-duplicate before splitting** and report results on unique symptom profiles (see the risks in `architecture.md`).

## 2. Public 41-disease symptom dataset (Kaggle, kaushil268)

- `Training.csv` has about 4,920 rows and 132 symptom columns plus a `prognosis` label. It also has a trailing empty column, which we will drop. `Testing.csv` is a small held-out file.
- The diseases range from Fungal infection, Allergy, GERD, Diabetes, Hypertension, Migraine, Malaria, Dengue and Typhoid to Hepatitis A–E, Tuberculosis, Pneumonia and more. That covers the client's **25+ diseases** requirement. It also lines up with the intents in `aiml_labelled_samples.json` (fever, malaria, diabetes, cold/flu, hypertension).
- **To verify when ingesting (Week 3):** the exact class count, the duplicate rate and the class balance.

## 3. SHAP explainability (Lundberg & Lee, 2017)

- A SHAP value is a feature's average marginal contribution to a prediction across all feature orderings. The values sum to `prediction − baseline`.
- `TreeExplainer` computes exact values for tree ensembles in polynomial time. That is fast enough for **per-request explanations in the API (under 100 ms target)**.
- For multi-class models we explain **only the predicted class** (or each of the top-3 classes). We show the top-N features and the direction they push in. This matches **TEST_8** (top feature = largest positive SHAP value).
- Fallback for linear models: `LinearExplainer`.

## 4. Symptom checker safety (Semigran et al., BMJ 2015)

- The study audited 23 online symptom checkers on standardised patient vignettes. The correct diagnosis was listed first only about a third of the time. Triage advice was often too cautious.
- **Design decisions this drives:**
  1. Return the **top-3 differential** with probabilities, not one label.
  2. Track **top-3 accuracy** as a metric, alongside top-1 accuracy.
  3. Put a **rule-based triage layer** on top of the model for red flags (for example SpO2 < 94 or BP ≥ 140/90). It escalates to "refer" whatever the model predicts.
  4. Show a clear "not a medical diagnosis" disclaimer in the UI and API docs.

## 5. Model cards (Mitchell et al., 2019)

- Sections we will fill in: model details, intended use and out-of-scope use, factors (age band, gender), metrics, evaluation data, training data, ethical considerations, caveats.
- **Bias audit plan:** report accuracy and macro-F1 for each gender (M/F) and age band (18–35, 36–55, 56–75) on the clinical-vitals dataset.

---

## Summary of design decisions

1. **Two data sources:** the public 41-disease symptom dataset (breadth: 25+ diseases) and the client's 800-row clinical vitals dataset (depth: vitals and labs).
2. **Models:** linear and decision-tree baselines, then RF/GBM as the primary models, tuned and logged in MLflow.
3. **Evaluation:** accuracy (≥ 0.80 required), macro-F1, top-3 accuracy, OvR ROC-AUC, per-class recall and subgroup metrics.
4. **Explainability:** SHAP `TreeExplainer` on every prediction.
5. **Safety:** top-k output, rule-based red-flag triage, and a disclaimer.
