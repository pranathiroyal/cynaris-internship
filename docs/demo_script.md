# 5-Minute Demo Script

A timed script for recording the Week 12 demo. Total: about 5:00.

## Before recording (setup, not recorded)

```powershell
# one-time: python -m venv .venv; .venv\Scripts\pip install -r requirements-dev.txt; .venv\Scripts\python.exe scripts\download_data.py
.venv\Scripts\python.exe scripts\train_final.py         # if models\ is empty
# Terminal 1 - API
.venv\Scripts\python.exe -m uvicorn disease_predictor.api.main:app --app-dir src --port 8000
# Terminal 2 - UI talking to the API
$env:API_URL = "http://127.0.0.1:8000"; .venv\Scripts\python.exe -m streamlit run src\disease_predictor\app\streamlit_app.py
```

Open these browser tabs in order:
1. GitHub repo README
2. `http://localhost:8501` (UI)
3. `http://127.0.0.1:8000/docs` (API)
4. GitHub Actions run (green)
5. `docs/model_card.md` on GitHub

Close notifications. Set browser zoom to about 110%.

---

## 0:00–0:30 · Problem and outcome (README)

> "A Nagpur hospital chain with 8 hospitals wanted a disease prediction and symptom checker with explanations. I built a system covering **41 diseases** from symptoms, plus a vitals-based model for 8 diagnoses. Every prediction comes with a **SHAP explanation** and medical-guideline triage rules. It's served through **FastAPI** and a **Streamlit** UI, with CI on every push."

Scroll briefly over the acceptance-criteria table (all ✅).

## 0:30–1:45 · Symptom checker (UI, tab 1)

1. Pick **Itching, Skin rash, Nodal skin eruptions** → *Check symptoms*.
   > "Top-3 list, not a single answer. That's a safety choice from the symptom-checker research I reviewed. On the right, SHAP shows *why*: nodal skin eruptions push hardest towards Fungal infection."
2. Clear. Pick **High fever, Chills, Sweating, Vomiting, Muscle pain**.
   > "Malaria first. Muscle pain, chills and sweating are the drivers. Blue bars push towards the prediction, red bars push away."
3. Clear. Pick **Weakness of one body side, Slurred speech, Headache**.
   > "Red flag: possible stroke. Rules escalate this to an **emergency**, whatever the model predicts."

## 1:45–2:45 · Clinical triage (UI, tab 2)

1. Age 45, fever, cough, breathlessness, chest pain, **SpO2 93**, BP 128/82 → *Assess patient*.
   > "This is client test case 1. The model says **Pneumonia 90%**, SHAP shows low SpO2 as the main reason, and the rules say *refer to a specialist*."
2. Change to no symptoms, SpO2 97, **BP 158/98** → *Assess*.
   > "An important limitation, handled safely. The client data never has BP above 130, so the model says *Healthy*. The API warns that the input is out of range, and the guideline rules override the model: **stage-2 hypertension, immediate referral**."

## 2:45–3:15 · API (Swagger `/docs`)

> "Same logic behind a documented REST API: 7 endpoints with input validation."

Open `POST /predict/symptoms` → *Try it out* → send `["itchng"]`.
> "A typo returns a 422 with a suggestion: *itching*."

## 3:15–4:15 · Evidence (reports)

Show `reports/experiment_report.md` charts:

> "I compared 16 configurations in MLflow. Random Forest won.
> - The public dataset is **94% duplicate rows**. Its test file overlaps training, which is why many projects report 100%. I de-duplicated first.
> - With half the symptoms removed, the model still gets **87%**.
> - In the client data, **every disease occurs in only one gender**, so I removed gender as an input.
> - A ceiling analysis shows the clinical data tops out around **78%**. We're at 76%."

Show `reports/figures/load_test_throughput.png`:
> "Load test with 50 concurrent clients: 0 errors. Optimisations raised throughput **5×**, from 11 to 53 requests per second."

## 4:15–4:45 · Model card and CI

Model card on GitHub: scroll to **Bias audit** and **Limitations**.
> "The model card documents the data, metrics, the gender finding, the remaining 8-point gap, and what has to happen before a clinical pilot."

GitHub Actions run:
> "CI runs lint, 101 tests on two Python versions, an API smoke test, a mini load test, and a Docker build."

## 4:45–5:00 · Close

> "To summarise: 41 diseases, 100% on clean test data and 87% with incomplete symptoms, SHAP on every prediction, guideline safety rules, and a documented API and UI. Next steps would be validation on real hospital data and calibrated probabilities. Thank you."

---

### Recording tips
- Record at 1080p. In OBS, use **Display capture** plus a microphone. On Windows, `Win + Alt + R` (Xbox Game Bar) also works for a single window.
- Do a dry run first. The symptom and clinical steps take about 10 clicks each.
- If the UI is slow on the first prediction, it's warming up. Run one prediction before you start recording.
