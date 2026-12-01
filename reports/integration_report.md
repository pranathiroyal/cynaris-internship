# Integration & Testing Report — Week 9

**Reproduce:**
```bash
python scripts/train_final.py                                       # serving models
uvicorn disease_predictor.api.main:app --app-dir src --port 8000    # API
python scripts/load_test.py --url http://127.0.0.1:8000 --label 1-worker-async
streamlit run src/disease_predictor/app/streamlit_app.py            # UI (set API_URL to use the API)
pytest                                                              # 101 tests
```
**Raw numbers:** [`load_test_results.json`](load_test_results.json) · API reference: [`docs/api.md`](../docs/api.md)

## 1. What was built

```
 Streamlit UI ──HTTP (API_URL set)──►  FastAPI  ──►  PredictionService ──► RF models (symptom 41 / clinical 8)
      └──── in-process (no API_URL) ────────────────►      │            ├─► SHAP TreeExplainer (per request)
                                                           │            └─► clinical_rules (triage, red flags)
                                                           └─ validation (Pydantic), request-id + timing middleware
```

| Component | File | Highlights |
|-----------|------|-----------|
| Service layer | `api/service.py` | Loads models + explainers once. Normalises symptom names with spelling suggestions. Out-of-range warnings. Model-vs-rules conflict warning |
| API | `api/main.py`, `api/schemas.py` | 7 endpoints, Pydantic validation with clinical ranges, OpenAPI docs, `X-Request-ID` / `X-Process-Time-ms` headers, structured request logs |
| UI | `app/streamlit_app.py` | Symptom checker, clinical form, text triage. Top-k chart, SHAP chart (blue = towards, red = away), triage banner (icon + label), table view. Works via the API or in-process |
| Red-flag rules | `models/clinical_rules.py` | Stroke signs, coma, GI bleeding, chest pain + breathlessness, fever + stiff neck → `emergency` |
| Rebuild script | `scripts/train_final.py` | Retrains the Week 6 selected configs in seconds (used by tests and CI) |

## 2. Integration tests

`tests/test_api_integration.py`: **28 tests** that go through HTTP against the real trained models (FastAPI `TestClient`).

| Area | What's verified |
|------|-----------------|
| Meta endpoints | `/health` reports ≥ 25 diseases (acceptance criterion). 41 + 8 classes, 131 symptoms. OpenAPI lists all 7 endpoints. Request-id/timing headers |
| Symptom prediction | Correct top disease. Probabilities sorted and within [0, 1]. SHAP explains the predicted class using only present symptoms. Name normalisation and de-duplication |
| Error handling | Unknown symptom → 422 with suggestions (`itchng` → `itching`). Empty list, `top_k=0`, missing body, SpO2 = 120, `fever: 2`, gender "X" → 422 |
| Safety | Red-flag symptoms → `emergency`. Out-of-range BP → warning + stage-2 rule. "Healthy" prediction with fired rules → explicit override warning |
| Fairness | **Same prediction for M and F** with otherwise identical input (gender isn't a model input) |
| Client test cases via API | TEST_1 to TEST_5 through `/triage` and `/predict/clinical` |

If `models/` is missing (fresh clone or CI), `tests/conftest.py` rebuilds the models in a temp folder first. Verified by deleting `models/` and running the suite: 28/28 pass.

**Full suite: 101 tests passing** (pipeline, rules, metrics, experiments, SHAP, 10 acceptance cases, API integration).

**Manual end-to-end check:** the Streamlit UI was driven in a browser in both modes (in-process and via FastAPI). Symptom prediction, clinical form (BP 158/98 → "Healthy" model output overridden by the "Immediate referral – stage 2 hypertension" banner), and text triage all worked.

## 3. Load test: 50 concurrent requests

**Method** (`scripts/load_test.py`): async `httpx` client with **exactly 50 requests in flight at all times** (closed loop, no think time). 500 requests per scenario after a 20-request warm-up, with randomised payloads (3–6 random symptoms; random vitals, including out-of-range ones).
**Hardware:** Windows 11 laptop, Intel i7-1165G7 (4 cores / 8 threads). The load generator runs on the **same machine**, so it competes with the server for CPU and the numbers are conservative.

### 3.1 Baseline: single request, no concurrency

| Endpoint | p50 | p95 | Server processing p50 |
|----------|----:|----:|----------------------:|
| `/predict/symptoms` + SHAP | 88 ms | 112 ms | 79 ms |
| `/predict/clinical` + SHAP | 27 ms | 33 ms | 18 ms |
| `/predict/symptoms` no SHAP | 11 ms | 15 ms | 4 ms |

### 3.2 Results at 50 concurrent clients

![Throughput](figures/load_test_throughput.png)
![p95 latency](figures/load_test_p95.png)

| Scenario | Before optimisation | After: 1 worker (threads) | **After: 1 worker (async)** | After: 4 workers (async) |
|----------|--------------------:|--------------------------:|----------------------------:|-------------------------:|
| Symptoms + SHAP: req/s · p95 | 6.5 · 9.6 s | 15.6 · 3.7 s | 14.4 · 3.8 s | **27.5** · 5.1 s |
| Clinical + SHAP: req/s · p95 | 5.7 · 12.5 s | 42.9 · 3.3 s | **78.7 · 1.8 s** | 43.0 · 3.4 s |
| Symptoms no SHAP: req/s · p95 | 16.9 · 3.6 s | 44.6 · 3.1 s | **118.1 · 1.2 s** | 51.9 · 2.7 s |
| Mixed (all endpoints): req/s · p95 | 10.9 · 11.3 s | 42.2 · 2.4 s | **53.4 · 1.9 s** | 47.6 · 2.8 s |
| Errors | 0 / 2,000 | 0 / 2,000 | 0 / 2,000 | 0 / 2,000 |

**Zero errors in 8,000 load-test requests.**

### 3.3 Optimisations (all kept, each measured)

| # | Change | Effect |
|---|--------|--------|
| 1 | **Probabilities from SHAP's compiled tree ensemble** instead of sklearn `predict_proba`. sklearn's Random Forest has per-tree Python overhead: 16 ms (300 trees) / 45 ms (500 trees) for **one** row. SHAP's C copy of the same trees takes **0.03 ms**. At startup, 200 random inputs are checked against sklearn (max difference 1e-15), with automatic fallback if they ever differ | Clinical 106 → 14 ms in-process |
| 2 | Removed a duplicate model call: the explainer reuses the probabilities already computed | Symptom −16 ms |
| 3 | SHAP on numpy arrays, and skip shap's internal additivity re-check (it re-runs the model). Additivity is still verified in the test suite | SHAP 55 → 35 ms |
| 4 | `n_jobs=1` at serving time (no thread pool inside each request) | Avoids nested parallelism |
| 5 | **`async def` endpoints** instead of sync handlers on FastAPI's 40-thread pool. The work is CPU-bound, so threads only fight over Python's interpreter lock (GIL) | No-SHAP 45 → 118 req/s, clinical 43 → 79 req/s |

Combined: mixed-traffic throughput **10.9 → 53.4 req/s (4.9×)**, p95 **11.3 s → 1.9 s**.

### 3.4 Interpretation

- **A closed loop with 50 clients is a stress test.** Every client fires again the moment it gets a reply, so latency ≈ 50 ÷ throughput (Little's law). 50 / 53.4 req/s ≈ 0.94 s mean, matching the measured 0.87 s. The p95 numbers show **queueing**, not slow processing; server processing time for one request stays at 1–80 ms.
- **The architecture target (p95 < 300 ms at 50 concurrent) is not met** on this laptop for SHAP endpoints. Exact SHAP over 41 classes × 300 trees costs about 40 ms of CPU per request, which caps one core at about 15–25 req/s.
- **4 workers on Windows:** the CPU-heavy symptom + SHAP endpoint **doubles** (14 → 27.5 req/s), but the light endpoints got slower. On Windows, uvicorn worker processes share one listening socket and requests aren't spread evenly. On top of that, 4 workers plus the load generator are more processes than this laptop has cores. On Linux (`gunicorn -k uvicorn.workers.UvicornWorker`, `SO_REUSEPORT`) multi-worker scaling is normally close to linear, but **that wasn't measured here**.
- **Real-world capacity:** for a 2,000-staff hospital chain, a busy hour of, say, 1,000 checks is about 0.3 req/s. One worker sustains **53 req/s mixed (~190,000 requests/hour)** with no errors, which is over 100× headroom.

### 3.5 Recommended deployment

| Setting | Value |
|---------|-------|
| Server | `uvicorn … --workers 1` on Windows. On Linux, gunicorn + uvicorn workers = number of physical cores |
| Endpoints | `async def` (current) |
| Clients that don't need explanations | send `"explain": false` (11 ms vs 88 ms) |
| Next steps if latency matters | Cache explanations for repeated symptom sets. Compute SHAP on demand (UI asks for it after showing the prediction). Explain only the top class with a smaller "explanation forest" |

## 4. Acceptance criteria status

| Criterion | Status |
|-----------|--------|
| Covers 25+ diseases | ✅ 41 (`/health`, `/diseases`) |
| Accuracy ≥ 80% | ✅ symptom model 1.000 test / 0.870 with half the symptoms missing (clinical model 0.758 at its data ceiling, see the Week 6 report) |
| SHAP explanations shown | ✅ in every API response and as a chart in the UI |
| Streamlit UI live | ✅ runs locally in both modes. Public hosting is planned for Week 12 |
| API documented on GitHub | ✅ `docs/api.md` + `docs/openapi.json` + live `/docs` |
