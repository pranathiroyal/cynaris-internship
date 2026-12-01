"""FastAPI serving layer.

Run:   uvicorn disease_predictor.api.main:app --app-dir src --port 8000
Docs:  http://127.0.0.1:8000/docs  (interactive OpenAPI) · docs/api.md
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from disease_predictor import __version__
from disease_predictor.api import schemas
from disease_predictor.api.service import PredictionService, UnknownSymptomError, ensure_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("disease_predictor.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("DISEASE_AUTO_BOOTSTRAP") == "1":  # download data + train if models/ is empty
        ensure_models()
    app.state.service = PredictionService()  # load models + SHAP explainers once
    log.info(
        "models loaded: symptom=%d classes, clinical=%d classes",
        len(app.state.service.symptom.classes),
        len(app.state.service.clinical.classes),
    )
    yield


app = FastAPI(
    title="Disease Prediction & Symptom Checker API",
    version=__version__,
    description=(
        "Predicts likely diseases from symptoms (41 diseases) or from symptoms + vitals "
        "(8 diagnoses), with a SHAP explanation per prediction and guideline-based triage.\n\n"
        f"**{schemas.DISCLAIMER}**"
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def timing_and_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.1f}"
    log.info(
        "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.exception_handler(UnknownSymptomError)
async def unknown_symptom_handler(_: Request, exc: UnknownSymptomError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Unknown symptom name(s). See GET /symptoms for the vocabulary.",
            "unknown": [{"input": k, "suggestions": v} for k, v in exc.unknown.items()],
        },
    )


def _service(request: Request) -> PredictionService:
    return request.app.state.service


@app.get("/health", response_model=schemas.HealthResponse, tags=["meta"])
async def health(request: Request):
    svc = _service(request)
    return {
        "status": "ok",
        "models_loaded": ["symptom", "clinical"],
        "n_diseases": len(svc.symptom.classes),
        "version": __version__,
    }


@app.get("/model-info", tags=["meta"], summary="Model types, hyperparameters and test metrics")
def model_info(request: Request):
    return _service(request).model_info()


@app.get("/diseases", tags=["meta"], summary="Diseases each model can predict")
def diseases(request: Request):
    svc = _service(request)
    return {"symptom_model": svc.symptom.classes, "clinical_model": svc.clinical.classes}


@app.get("/symptoms", tags=["meta"], summary="Symptom vocabulary for /predict/symptoms")
def symptoms(request: Request):
    return {"count": len(_service(request).symptoms), "symptoms": _service(request).symptoms}


@app.post(
    "/predict/symptoms",
    response_model=schemas.PredictionResponse,
    tags=["predict"],
    summary="Top-k diseases from a list of symptoms (41 diseases)",
)
async def predict_symptoms(body: schemas.SymptomRequest, request: Request):
    return _service(request).predict_symptoms(body.symptoms, top_k=body.top_k, explain=body.explain)


@app.post(
    "/predict/clinical",
    response_model=schemas.PredictionResponse,
    tags=["predict"],
    summary="Top-k diagnoses from symptoms + vitals (8 diagnoses) with rule-based triage",
)
async def predict_clinical(body: schemas.ClinicalRequest, request: Request):
    fields = body.model_dump(exclude={"top_k", "explain"})
    return _service(request).predict_clinical(fields, top_k=body.top_k, explain=body.explain)


@app.post(
    "/triage",
    response_model=schemas.TriageResponse,
    tags=["predict"],
    summary="Guideline rules only, from a free-text 'Key:value' vitals string",
)
async def triage(body: schemas.TriageRequest, request: Request):
    result = _service(request).triage_text(body.text)
    if not result["parsed"]:
        raise HTTPException(status_code=422, detail="No 'Key:value' pairs found in text.")
    return result
