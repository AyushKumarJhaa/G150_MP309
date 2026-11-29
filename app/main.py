"""FastAPI prediction service for MP309 Helpline Call Length (Dehradun)."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.mp309.cleaning import prepare_inference_features
from src.mp309.config import load_params, resolve_path


class JsonLineFormatter(logging.Formatter):
    """Format log records as single-line JSON objects for stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload)


def setup_logger() -> logging.Logger:
    """Configure structured JSON logging to stdout only."""
    log = logging.getLogger("mp309.api")
    log.setLevel(logging.INFO)
    log.propagate = False
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLineFormatter())
        log.addHandler(handler)
    return log


logger = setup_logger()
_state: dict[str, Any] = {"model": None, "params": None}


def get_model_and_params() -> tuple[Any, dict[str, Any]]:
    """Lazily load params.yaml and the champion joblib model."""
    if _state["params"] is None:
        _state["params"] = load_params()
    if _state["model"] is None:
        model_path_env = os.environ.get("MODEL_PATH")
        model_path = resolve_path(model_path_env or _state["params"]["serving"]["model_path"])
        if model_path.exists():
            _state["model"] = joblib.load(model_path)
    return _state["model"], _state["params"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_model_and_params()
    yield


app = FastAPI(title="MP309 Helpline Call Length API", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    """Exact input schema required by Dehradun Citizen Helpline."""

    model_config = ConfigDict(extra="forbid")

    queue_wait_sec: float
    agent_exp_months: float = Field(..., le=150)
    previous_calls: int = Field(..., ge=0)
    issue_count: int
    hour: int
    caller_age: int
    language: str
    team: str


class PredictResponse(BaseModel):
    prediction: float


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and readiness probe endpoint."""
    model, _ = get_model_and_params()
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Predict call length in minutes and emit a structured JSON log line."""
    start = time.perf_counter()
    model, params = get_model_and_params()
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    row = pd.DataFrame([request.model_dump()])
    features = prepare_inference_features(row, params)
    pred_val = max(0.0, float(model.predict(features)[0]))
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    # Log operational metadata only; never log personal caller details.
    logger.info(
        "prediction_served",
        extra={
            "extra_fields": {
                "event": "prediction",
                "team": request.team,
                "language": request.language,
                "prediction_min": round(pred_val, 4),
                "latency_ms": latency_ms,
            }
        },
    )
    return PredictResponse(prediction=round(pred_val, 4))
