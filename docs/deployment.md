# Deployment Guide

Three ways to run the system, from quickest to most production-like. All of them use the same code and models.

| | Local (dev) | Docker Compose | Streamlit Community Cloud |
|---|---|---|---|
| Runs | API + UI on your machine | API + UI containers | UI only (models in-process) |
| Models | `scripts/train_final.py` | Trained at image build | Trained on first start |
| Good for | Development, demo recording | Hospital server / VM | Public "live" demo link |

**Prerequisites:** Python 3.10–3.14 and internet access on first run, to download the public dataset (~1.4 MB from GitHub).

---

## 1. Local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # runtime only
# pip install -r requirements-dev.txt    # + MLflow, matplotlib, pytest, ruff (experiments, tests)

python scripts/download_data.py          # public 41-disease dataset
python scripts/train_final.py            # -> models/symptom, models/clinical (~10 s)

uvicorn disease_predictor.api.main:app --app-dir src --port 8000
# open http://127.0.0.1:8000/docs
```

UI in a second terminal:

```bash
# macOS/Linux
API_URL=http://127.0.0.1:8000 streamlit run src/disease_predictor/app/streamlit_app.py
```
```powershell
# Windows PowerShell
$env:API_URL = "http://127.0.0.1:8000"; streamlit run src/disease_predictor/app/streamlit_app.py
```

Leave `API_URL` unset and the UI loads the models itself, with no API needed.

## 2. Docker Compose

```bash
docker compose up --build
# API: http://localhost:8000/docs     UI: http://localhost:8501
```

- One image (`Dockerfile`, `python:3.12-slim`). Data download and model training run **at build time**, so containers start in seconds.
- Runs as a non-root user and has a `HEALTHCHECK` on `/health`. The UI waits for the API to be healthy.
- CI builds the image and checks that `/health` responds (`docker` job in the workflow).

> The Docker setup was written for this milestone and is built and checked by CI. It wasn't built on the development laptop, because Docker Desktop wasn't running there.

## 3. Streamlit Community Cloud (public demo link)

1. Push the repository to GitHub.
2. On share.streamlit.io: **Create app** → pick the repo and branch.
3. **Main file path:** `streamlit_app.py`. This sits next to `requirements.txt`, so Cloud installs the runtime dependencies.
4. **Advanced settings → Python version:** 3.12.
5. Deploy. The first start downloads the dataset and trains both models (about 20–40 s), then the app loads. Later visits reuse the trained models until the app restarts.

Cloud runs the UI in **in-process mode** (no separate API). Paste the app URL into the README and the milestone form.

## 4. Linux server (production-style)

```bash
pip install -r requirements.txt gunicorn
python scripts/download_data.py && python scripts/train_final.py
gunicorn disease_predictor.api.main:app --chdir src \
  -k uvicorn.workers.UvicornWorker -w 4 -b 0.0.0.0:8000 --timeout 60
```

- **Workers:** about 1 per physical core. SHAP is CPU-bound (~40 ms per symptom request), so throughput scales with workers on Linux. On Windows, use 1 async worker (see the integration report).
- Put **nginx** (or the hospital's reverse proxy) in front for HTTPS, request size limits and rate limiting.
- **Authentication** isn't built in. Add an API-key header check or the hospital's SSO at the proxy before exposing the API outside a trusted network.

## Configuration

| Variable | Used by | Default | Meaning |
|----------|---------|---------|---------|
| `API_URL` | UI | unset | If set, the UI calls this API; otherwise it runs in-process |
| `DISEASE_MODELS_DIR` | API, UI | `models/` (repo root) | Where `symptom/` and `clinical/` model folders live |
| `DISEASE_AUTO_BOOTSTRAP` | API | unset | `1` = download data and train models at startup if missing |

## Health, logs, monitoring

- `GET /health` gives liveness and the models loaded. `GET /model-info` gives model versions, hyperparameters and test metrics.
- Each request logs one line: `request_id`, method, path, status, `duration_ms`. Request bodies (patient data) are **never logged**.
- Responses carry `X-Request-ID` and `X-Process-Time-ms` for tracing.
- What to watch, and when to retrain: [model card §11.1](model_card.md#111-monitoring-and-maintenance).

## Updating the models

```bash
pip install -r requirements-dev.txt
python scripts/run_experiments.py                       # grid search, logged to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db       # compare runs
# If a new configuration wins: update SELECTED_*_MODEL in src/disease_predictor/config.py,
# re-run scripts/train_final.py, update docs/model_card.md, redeploy.
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `FileNotFoundError: Missing models` | Run `scripts/download_data.py` then `scripts/train_final.py`, or set `DISEASE_AUTO_BOOTSTRAP=1` |
| UI says "Could not start the backend" | Check that `API_URL` points to a running API (`curl $API_URL/health`) |
| `422` with `unknown` symptoms | Use names from `GET /symptoms`. The response suggests close matches |
| Slow responses under load | Send `"explain": false` when SHAP isn't needed, or add workers (Linux) |
