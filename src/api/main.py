"""FastAPI inference service for the Delhi bus segment travel-time model.

The model predicts travel_time_s (seconds) for one stop-to-stop segment,
given the 25 pre-computed features in data/processed/feature_spec.json.
It does NOT compute real-time features (e.g. prev_bus_tt_s, headway_s)
from a live bus feed - see docs/api.md.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.api import explain_service
from src.api.model_service import model_service
from src.api.schemas import (
    BatchRequest,
    BatchResponse,
    ExplainResponse,
    PredictionRequest,
    PredictionResponse,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("delhi_bus_delay_api")

# The underlying model wrapper (src.models.evaluate.predict) already clips
# raw predictions at >= 1.0 second before returning them. This floor at 0.0
# is a defensive second layer at the API boundary: if model_service is ever
# pointed at a model that does NOT do its own clipping, the API still never
# reports a negative travel time to a caller.
MIN_RETURNED_PREDICTION_S = 0.0

# Prometheus metrics. Module-level singletons (registered once, at import
# time, on the default registry) - the usual prometheus_client pattern.
PREDICTIONS_TOTAL = Counter(
    "predictions_total", "Total number of individual predictions served", ["endpoint"]
)
REQUEST_LATENCY_SECONDS = Histogram(
    "request_latency_seconds", "Request latency in seconds, for the prediction endpoints", ["endpoint"]
)
PREDICTED_TRAVEL_TIME_SECONDS = Histogram(
    "predicted_travel_time_seconds", "Predicted travel_time_s values returned to callers",
    ["endpoint"], buckets=(10, 20, 30, 45, 60, 90, 120, 180, 300, 600, float("inf")),
)
MODEL_INFO = Gauge(
    "model_info", "Currently loaded model (always 1; alias/version identify which)",
    ["model_alias", "model_version"],
)
EXPLANATIONS_TOTAL = Counter("explanations_total", "Total number of live SHAP explanations served")

# Path -> the "single"/"batch"/"explain" label used by request_latency_seconds.
_METRICS_ENDPOINT_LABELS = {"/predict": "single", "/predict/batch": "batch", "/explain": "explain"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model_service.load()
        info = model_service.info()
        MODEL_INFO.labels(model_alias=str(info["alias"]), model_version=str(info["version"])).set(1)
        logger.info('{"event": "startup", "model_loaded": true}')
    except Exception:
        logger.error(
            '{"event": "startup", "model_loaded": false, "load_error": "%s"}' % model_service.load_error
        )
    # The SHAP explainer is built lazily, on the first /explain call (see
    # src/api/explain_service.py) - building it (~10s) at startup instead
    # would make every process start pay that cost even when /explain is
    # never called, which matters a lot for short-lived test processes.
    yield


app = FastAPI(
    title="Delhi Bus Delay Prediction API",
    description=(
        "Predicts stop-to-stop segment travel time (seconds) for Delhi bus "
        "routes from pre-computed features. Model: lightgbm_l1, served from "
        "the W&B model registry (delhi-bus-delay-model)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _page(filename: str) -> FileResponse:
    # max-age is generous since the build script re-runs (and the image
    # rebuilds) on every deploy; a stale cache just means an old snapshot,
    # never broken content.
    return FileResponse(STATIC_DIR / filename, headers={"Cache-Control": "public, max-age=300"})


@app.get("/", include_in_schema=False)
async def page_counter():
    return _page("index.html")


@app.get("/trip", include_in_schema=False)
async def page_trip():
    return _page("trip.html")


@app.get("/data", include_in_schema=False)
async def page_data():
    return _page("data.html")


@app.get("/models", include_in_schema=False)
async def page_models():
    return _page("models.html")


@app.get("/pipeline", include_in_schema=False)
async def page_pipeline():
    return _page("pipeline.html")


@app.get("/about", include_in_schema=False)
async def page_about():
    return _page("about.html")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        latency_ms = (time.perf_counter() - start) * 1000
        logger.error(
            '{"request_id": "%s", "path": "%s", "status": 500, "latency_ms": %.2f}'
            % (request_id, request.url.path, latency_ms)
        )
        raise
    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(
        '{"request_id": "%s", "path": "%s", "status": %d, "latency_ms": %.2f}'
        % (request_id, request.url.path, response.status_code, latency_ms)
    )
    response.headers["X-Request-ID"] = request_id
    endpoint_label = _METRICS_ENDPOINT_LABELS.get(request.url.path)
    if endpoint_label:
        REQUEST_LATENCY_SECONDS.labels(endpoint=endpoint_label).observe(latency_ms / 1000)
    return response


def _require_model_loaded() -> None:
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded")


def _predict_one(request: PredictionRequest, request_id: str, endpoint_label: str = "single") -> PredictionResponse:
    df = pd.DataFrame([request.model_dump()])
    raw_pred = model_service.predict(df)[0]
    predicted = max(float(raw_pred), MIN_RETURNED_PREDICTION_S)
    info = model_service.info()
    PREDICTIONS_TOTAL.labels(endpoint=endpoint_label).inc()
    PREDICTED_TRAVEL_TIME_SECONDS.labels(endpoint=endpoint_label).observe(predicted)
    return PredictionResponse(
        predicted_travel_time_s=predicted,
        model_alias=info["alias"],
        model_version=info["version"],
        request_id=request_id,
    )


def _explain_one(request: PredictionRequest, request_id: str) -> ExplainResponse:
    df = pd.DataFrame([request.model_dump()])
    info = model_service.info()
    raw_model = model_service.raw_model()
    model_name = info["model_name"]
    if not explain_service.is_supported(raw_model, model_name):
        raise HTTPException(
            status_code=501,
            detail=(
                f"Live explanations aren't supported for the currently-served model "
                f"({model_name}); see docs/explainability.md."
            ),
        )
    result = explain_service.explain_row(
        raw_model, model_name, df, info["feature_columns"], info["categorical_features"]
    )
    predicted = max(result["predicted_travel_time_s"], MIN_RETURNED_PREDICTION_S)
    EXPLANATIONS_TOTAL.inc()
    return ExplainResponse(
        predicted_travel_time_s=predicted,
        base_value_s=result["base_value_s"],
        contributions=result["contributions"],
        model_alias=info["alias"],
        model_version=info["version"],
        request_id=request_id,
    )


@app.get("/health")
async def health():
    if not model_service.is_loaded:
        content = {"status": "degraded", "model_loaded": False}
        if model_service.load_error:
            content["load_error"] = model_service.load_error
        return JSONResponse(status_code=503, content=content)
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
async def model_info():
    _require_model_loaded()
    return model_service.info()


@app.get("/metrics", include_in_schema=False)
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, http_request: Request):
    _require_model_loaded()
    request_id = getattr(http_request.state, "request_id", str(uuid.uuid4()))
    return _predict_one(request, request_id)


@app.post("/explain", response_model=ExplainResponse)
async def explain(request: PredictionRequest, http_request: Request):
    _require_model_loaded()
    request_id = getattr(http_request.state, "request_id", str(uuid.uuid4()))
    return _explain_one(request, request_id)


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch: BatchRequest, http_request: Request):
    _require_model_loaded()
    request_id = getattr(http_request.state, "request_id", str(uuid.uuid4()))
    predictions = [_predict_one(req, f"{request_id}-{i}", endpoint_label="batch") for i, req in enumerate(batch.requests)]
    return BatchResponse(predictions=predictions)
