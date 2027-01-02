"""Shared MLflow client and S3 endpoint configuration."""

import os

import mlflow

from hsl_citybike.config import (
    EXPERIMENT_NAME,
    MINIO_ACCESS_KEY,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
    MLFLOW_TRACKING_URI,
)


def configure_mlflow(set_experiment: bool = False) -> None:
    scheme = "https" if MINIO_SECURE else "http"
    endpoint = MINIO_ENDPOINT.removeprefix("http://").removeprefix("https://")
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", f"{scheme}://{endpoint}")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", MINIO_ACCESS_KEY)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", MINIO_SECRET_KEY)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if set_experiment:
        mlflow.set_experiment(EXPERIMENT_NAME)
