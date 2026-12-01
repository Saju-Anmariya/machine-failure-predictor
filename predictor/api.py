"""FastAPI service: scores sensor readings and serves the alert dashboard.

Run locally:
    uvicorn predictor.api:app --reload
Then open http://localhost:8000 (dashboard) or http://localhost:8000/docs (API docs).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from predictor import __version__
from predictor import config as C
from predictor.model import FailurePredictor
from predictor.monitor import Monitor
from predictor.schemas import Alert, BatchRequest, MachineReading, Prediction, SensorReading

state: dict = {"predictor": None, "monitor": Monitor()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", C.MODEL_PATH))
    state["predictor"] = FailurePredictor.load(model_path)
    print(f"[api] loaded model from {model_path} (alert threshold {state['predictor'].threshold:.3f})")
    yield


app = FastAPI(
    title="Machine Failure Predictor",
    description="Predictive maintenance API: scores machine sensor readings and raises "
    "alerts before a breakdown. Trained on the AI4I 2020 Predictive Maintenance dataset.",
    version=__version__,
    lifespan=lifespan,
)


def _predictor() -> FailurePredictor:
    if state["predictor"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return state["predictor"]


# --- Health & model info ------------------------------------------------------


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok", "model_loaded": state["predictor"] is not None, "version": __version__}


@app.get("/model/info", tags=["system"])
def model_info() -> dict:
    return _predictor().info()


# --- Stateless scoring ----------------------------------------------------------


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(reading: SensorReading) -> dict:
    """Score a single reading without storing it."""
    return _predictor().predict([reading.to_record()])[0]


@app.post("/predict/batch", response_model=list[Prediction], tags=["prediction"])
def predict_batch(batch: BatchRequest) -> list[dict]:
    """Score up to 1000 readings at once."""
    return _predictor().predict([r.to_record() for r in batch.readings])


# --- Live monitoring --------------------------------------------------------------


@app.post("/readings", tags=["monitoring"])
def ingest_reading(reading: MachineReading) -> dict:
    """Ingest a live reading from a machine, score it and raise an alert if needed."""
    record = reading.to_record()
    prediction = _predictor().predict([record])[0]
    alert = state["monitor"].record(reading.machine_id, record, prediction, reading.timestamp)
    return {"machine_id": reading.machine_id, **prediction, "alert": alert}


@app.get("/machines", tags=["monitoring"])
def machines() -> list[dict]:
    """Latest state and recent probability history for every machine."""
    return state["monitor"].machines()


@app.get("/alerts", response_model=list[Alert], tags=["monitoring"])
def alerts(limit: int = Query(50, ge=1, le=200), include_acknowledged: bool = True) -> list[dict]:
    return state["monitor"].alerts(limit, include_acknowledged)


@app.post("/alerts/{alert_id}/ack", response_model=Alert, tags=["monitoring"])
def acknowledge(alert_id: int) -> dict:
    alert = state["monitor"].acknowledge(alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    return alert


@app.get("/summary", tags=["monitoring"])
def summary() -> dict:
    return state["monitor"].summary()


@app.post("/reset", tags=["monitoring"])
def reset() -> dict:
    """Clear all live state (useful between demos)."""
    state["monitor"].reset()
    return {"status": "cleared"}


# --- Dashboard ----------------------------------------------------------------------

app.mount("/static", StaticFiles(directory=C.DASHBOARD_DIR), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(C.DASHBOARD_DIR / "index.html")
