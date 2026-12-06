"""FastAPI service for the Wine cultivar classifier trained by ``train.py``.

Run from the ``backend`` folder::

    uvicorn main:app --reload

Endpoints
---------
GET  /               health check (used by the Streamlit sidebar)
GET  /model/info     model card: metrics, CV leaderboard, feature ranges, importances
POST /predict        one wine  -> class, confidence, class probabilities, warnings
POST /predict/batch  many wines (max 5000) in one request

Interactive docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(__file__).resolve().parent / "model" / "wine_model.joblib"
LOGGER = logging.getLogger("wine_api")

EXAMPLE_WINE = {
    "alcohol": 14.06,
    "malic_acid": 2.15,
    "ash": 2.61,
    "alcalinity_of_ash": 17.6,
    "magnesium": 121.0,
    "total_phenols": 2.6,
    "flavanoids": 2.51,
    "nonflavanoid_phenols": 0.31,
    "proanthocyanins": 1.25,
    "color_intensity": 5.05,
    "hue": 1.06,
    "od280_od315_of_diluted_wines": 3.58,
    "proline": 1295.0,
}


class WineFeatures(BaseModel):
    """Chemical analysis of one wine (the 13 features of the UCI Wine dataset)."""

    # extra="forbid": a typo such as "prolin" is rejected (422) instead of silently ignored
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_WINE]})

    alcohol: float = Field(..., gt=0, description="Alcohol content (% vol)")
    malic_acid: float = Field(..., ge=0, description="Malic acid")
    ash: float = Field(..., ge=0, description="Ash")
    alcalinity_of_ash: float = Field(..., ge=0, description="Alcalinity of ash")
    magnesium: float = Field(..., ge=0, description="Magnesium")
    total_phenols: float = Field(..., ge=0, description="Total phenols")
    flavanoids: float = Field(..., ge=0, description="Flavanoids")
    nonflavanoid_phenols: float = Field(..., ge=0, description="Non-flavanoid phenols")
    proanthocyanins: float = Field(..., ge=0, description="Proanthocyanins")
    color_intensity: float = Field(..., ge=0, description="Color intensity")
    hue: float = Field(..., ge=0, description="Hue")
    od280_od315_of_diluted_wines: float = Field(..., ge=0, description="OD280/OD315 of diluted wines")
    proline: float = Field(..., ge=0, description="Proline")


class Prediction(BaseModel):
    class_id: int = Field(..., description="0, 1 or 2")
    class_name: str
    confidence: float = Field(..., description="Probability of the predicted class")
    probabilities: dict[str, float]
    warnings: list[str] = Field(
        default_factory=list,
        description="Features outside the range seen during training (prediction may be unreliable)",
    )


class BatchRequest(BaseModel):
    instances: list[WineFeatures] = Field(..., min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    model_name: str
    model_version: str
    n_instances: int
    predictions: list[Prediction]


ml: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model ONCE at start-up instead of from disk on every request."""
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"{MODEL_PATH} not found - run `python train.py` first.")
    bundle = joblib.load(MODEL_PATH)
    ml["model"], ml["metadata"] = bundle["model"], bundle["metadata"]
    LOGGER.info("Loaded %s v%s", ml["metadata"]["model_name"], ml["metadata"]["model_version"])
    yield
    ml.clear()


app = FastAPI(
    title="Wine Cultivar Classifier API",
    description="Serves the model trained by `train.py` to the Streamlit dashboard.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Expose server-side latency so clients can monitor it."""
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


def _range_warnings(row: dict[str, float]) -> list[str]:
    stats = ml["metadata"]["feature_stats"]
    warnings = []
    for feature, value in row.items():
        low, high = stats[feature]["min"], stats[feature]["max"]
        if not low <= value <= high:
            warnings.append(f"{feature}={value:g} is outside the training range [{low:g}, {high:g}]")
    return warnings


def _predict(wines: list[WineFeatures]) -> list[Prediction]:
    model, meta = ml["model"], ml["metadata"]
    rows = [wine.model_dump() for wine in wines]
    frame = pd.DataFrame.from_records(rows, columns=meta["feature_names"])
    try:
        probabilities = model.predict_proba(frame)
    except Exception as exc:  # surface model errors as a clean 500
        LOGGER.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    class_names = meta["class_names"]
    predictions = []
    for row, proba in zip(rows, probabilities):
        best = int(proba.argmax())
        class_id = int(model.classes_[best])
        predictions.append(
            Prediction(
                class_id=class_id,
                class_name=class_names[class_id],
                confidence=round(float(proba[best]), 4),
                probabilities={
                    class_names[int(c)]: round(float(p), 4) for c, p in zip(model.classes_, proba)
                },
                warnings=_range_warnings(row),
            )
        )
    return predictions


@app.get("/", status_code=status.HTTP_200_OK, tags=["health"])
def health() -> dict[str, Any]:
    meta = ml.get("metadata", {})
    return {
        "status": "healthy",
        "model_loaded": "model" in ml,
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
    }


@app.get("/model/info", tags=["model"])
def model_info() -> dict[str, Any]:
    return ml["metadata"]


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(wine: WineFeatures) -> Prediction:
    return _predict([wine])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(batch: BatchRequest) -> BatchResponse:
    meta = ml["metadata"]
    return BatchResponse(
        model_name=meta["model_name"],
        model_version=meta["model_version"],
        n_instances=len(batch.instances),
        predictions=_predict(batch.instances),
    )
