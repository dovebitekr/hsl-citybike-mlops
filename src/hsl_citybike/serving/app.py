from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
import logging
import os
from typing import Dict, Optional, Tuple
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from hsl_citybike.config import (
    MIN_DURATION_SEC,
    MINIO_ACCESS_KEY,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)
from hsl_citybike.data.ingest import get_minio_client
from hsl_citybike.data.preprocess import (
    FEATURE_COLUMNS,
    haversine_meters,
    load_stations_from_minio,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
HELSINKI_TZ = ZoneInfo("Europe/Helsinki")


class TripRequest(BaseModel):
    dep_station_id: str = Field(..., example="042")
    ret_station_id: str = Field(..., example="149")
    departure_time: str = Field(..., example="2025-05-15T08:30:00")


class TripResponse(BaseModel):
    predicted_duration_sec: float
    predicted_duration_min: float
    haversine_distance_m: float
    model_version: str


@dataclass
class ModelState:
    model: Optional[object] = None
    model_version: str = "unloaded"
    stations: Dict[str, Tuple[float, float]] = field(default_factory=dict)


state = ModelState()


def configure_mlflow() -> None:
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", f"http://{MINIO_ENDPOINT}")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", MINIO_ACCESS_KEY)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", MINIO_SECRET_KEY)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def load_production_model() -> Tuple[object, str]:
    client = MlflowClient()
    versions = client.search_model_versions(
        filter_string=f"name='{REGISTERED_MODEL_NAME}' and tag.stage='Production'"
    )
    if not versions:
        raise RuntimeError(f"No Production model found for {REGISTERED_MODEL_NAME}")

    mv = max(versions, key=lambda v: int(v.version))
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{mv.version}"
    logger.info("Loading model from %s", model_uri)
    model = mlflow.lightgbm.load_model(model_uri)
    model.set_params(n_jobs=1)
    return model, str(mv.version)


def load_station_lookup() -> Dict[str, Tuple[float, float]]:
    minio_client = get_minio_client()
    stations_df = load_stations_from_minio(minio_client)
    lookup: Dict[str, Tuple[float, float]] = {}
    for _, row in stations_df.iterrows():
        sid = str(row["station_id"]).strip()
        lat, lon = float(row["lat"]), float(row["lon"])
        if sid.isdigit() and np.isfinite(lat) and np.isfinite(lon):
            lookup[sid] = (lat, lon)
    return lookup


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_mlflow()
    state.stations = load_station_lookup()
    state.model, state.model_version = load_production_model()
    logger.info(
        "Service ready with model version %s and %d stations",
        state.model_version,
        len(state.stations),
    )
    yield
    logger.info("Shutting down prediction service")


app = FastAPI(title="HSL City Bike Trip Duration API", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


def build_single_feature_row(req: TripRequest) -> Tuple[pd.DataFrame, float]:
    dep_id = req.dep_station_id.strip().zfill(3)
    ret_id = req.ret_station_id.strip().zfill(3)

    if dep_id not in state.stations:
        raise HTTPException(status_code=400, detail=f"Unknown departure station: {dep_id}")
    if ret_id not in state.stations:
        raise HTTPException(status_code=400, detail=f"Unknown return station: {ret_id}")

    raw_time = req.departure_time.strip()
    if "T" not in raw_time and " " not in raw_time:
        raise HTTPException(
            status_code=400, detail=f"Timestamp must include time: {req.departure_time}"
        )

    try:
        dt = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid ISO departure_time: {req.departure_time}"
        ) from exc

    if dt.tzinfo is not None:
        dt = dt.astimezone(HELSINKI_TZ)

    dep_lat, dep_lon = state.stations[dep_id]
    ret_lat, ret_lon = state.stations[ret_id]
    distance_m = float(
        haversine_meters(
            np.array([dep_lat]),
            np.array([dep_lon]),
            np.array([ret_lat]),
            np.array([ret_lon]),
        )[0]
    )

    row = {
        "dep_station_id": int(dep_id),
        "ret_station_id": int(ret_id),
        "hour": dt.hour,
        "day_of_week": dt.weekday(),
        "is_weekend": int(dt.weekday() >= 5),
        "month": dt.month,
        "dep_lat": dep_lat,
        "dep_lon": dep_lon,
        "ret_lat": ret_lat,
        "ret_lon": ret_lon,
        "haversine_distance_m": distance_m,
        "is_round_trip": int(dep_id == ret_id),
    }
    return pd.DataFrame([row])[FEATURE_COLUMNS], distance_m


@app.get("/live")
def live() -> Dict[str, str]:
    return {"status": "alive"}


@app.get("/ready")
@app.get("/health")
def health() -> Dict[str, object]:
    if state.model is None or not state.stations:
        raise HTTPException(status_code=503, detail="Service not ready")
    return {
        "status": "ok",
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": state.model_version,
        "station_count": len(state.stations),
    }


@app.post("/predict", response_model=TripResponse)
def predict(req: TripRequest) -> TripResponse:
    if state.model is None or not state.stations:
        raise HTTPException(status_code=503, detail="Service not ready")

    features, distance_m = build_single_feature_row(req)
    raw_pred = float(state.model.predict(features)[0])
    if not np.isfinite(raw_pred):
        raise HTTPException(status_code=500, detail="Model produced non-finite prediction")
    pred_sec = max(float(MIN_DURATION_SEC), raw_pred)
    return TripResponse(
        predicted_duration_sec=round(pred_sec, 1),
        predicted_duration_min=round(pred_sec / 60.0, 2),
        haversine_distance_m=round(distance_m, 1),
        model_version=state.model_version,
    )