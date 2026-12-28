"""Central configuration for HSL City Bike MLOps pipeline."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# HSL Open Data URLs
HSL_TRIPS_BASE_URL = "https://infopalvelut.storage.hsldev.com/citybikes"
HSL_GBFS_URL = "https://gbfs.theta.fifteen.eu/gbfs/2.3/helsinki/en/gbfs.json"

# MinIO (S3-compatible object storage)
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"

DATA_BUCKET = os.getenv("DATA_BUCKET", "hsl-citybike-data")
MLFLOW_BUCKET = os.getenv("MLFLOW_BUCKET", "mlflow")

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "hsl-citybike-duration")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "HslCityBikeDurationLGBM")

# Target & Feature definitions
TARGET_COL = "duration_sec"
MIN_DURATION_SEC = 60          # Filter out < 1 min accidental unlocks
MAX_DURATION_SEC = 7200        # Filter out > 2 hr outliers
MIN_DISTANCE_M = 10            # Filter out 0m stationary returns
MAX_DISTANCE_M = 50000         # Filter out > 50 km GPS glitches
