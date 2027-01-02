import argparse
from datetime import datetime
import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Tuple
import warnings

from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, RegressionPreset, TargetDriftPreset
from evidently.report import Report
from evidently.test_suite import TestSuite
from evidently.tests import TestShareOfDriftedColumns, TestValueMAE
from evidently.ui.workspace import Workspace
from minio import Minio
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from hsl_citybike.config import (
    DATA_BUCKET,
    MINIO_ACCESS_KEY,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    TARGET_COL,
)
from hsl_citybike.data.ingest import get_minio_client
from hsl_citybike.data.preprocess import FEATURE_COLUMNS

warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = ["dep_station_id", "ret_station_id", "is_weekend", "is_round_trip"]
NUMERICAL_FEATURES = [
    c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES and c != "month"
]
DRIFT_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
EVIDENTLY_WORKSPACE_DIR = "evidently_workspace"
EVIDENTLY_PROJECT_NAME = "hsl-citybike-monitoring"


def configure_mlflow() -> None:
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", f"http://{MINIO_ENDPOINT}")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", MINIO_ACCESS_KEY)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", MINIO_SECRET_KEY)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def get_production_model_and_reference() -> Tuple[object, str, pd.DataFrame]:
    client = MlflowClient()
    versions = client.search_model_versions(
        filter_string=f"name='{REGISTERED_MODEL_NAME}' and tag.stage='Production'"
    )
    if not versions:
        raise RuntimeError(f"No Production model found for {REGISTERED_MODEL_NAME}")

    mv = max(versions, key=lambda v: int(v.version))
    model_tag = f"{REGISTERED_MODEL_NAME}-{mv.version}"
    model = mlflow.lightgbm.load_model(f"models:/{REGISTERED_MODEL_NAME}/{mv.version}")

    with tempfile.TemporaryDirectory() as tmpdir:
        ref_path = client.download_artifacts(mv.run_id, "reference.parquet", tmpdir)
        ref_df = pd.read_parquet(ref_path)

    logger.info("Loaded %s and reference.parquet (%d rows)", model_tag, len(ref_df))
    return model, model_tag, ref_df


def build_column_mapping() -> ColumnMapping:
    return ColumnMapping(
        target=TARGET_COL,
        prediction="prediction",
        numerical_features=NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )


def load_month_parquet(client: Minio, year: int, month: int) -> pd.DataFrame:
    object_name = f"processed/trips/{year}-{month:02d}.parquet"
    obj = client.get_object(DATA_BUCKET, object_name)
    try:
        payload = obj.read()
    finally:
        obj.close()
        obj.release_conn()
    return pd.read_parquet(io.BytesIO(payload))


def upload_bytes_to_minio(
    client: Minio, object_name: str, payload: bytes, content_type: str
) -> None:
    client.put_object(
        bucket_name=DATA_BUCKET,
        object_name=object_name,
        data=io.BytesIO(payload),
        length=len(payload),
        content_type=content_type,
    )


def get_or_create_project(workspace: Workspace, project_name: str):
    existing = workspace.search_project(project_name)
    if existing:
        return existing[0]
    project = workspace.create_project(project_name)
    project.description = "Monthly data drift and regression quality for HSL city bikes"
    project.save()
    return project


def evaluate_month(
    minio_client: Minio,
    workspace: Workspace,
    project,
    model: object,
    model_tag: str,
    ref_df: pd.DataFrame,
    year: int,
    month: int,
    max_rows: int,
    mae_threshold: float,
) -> Dict[str, object]:
    curr_df = load_month_parquet(minio_client, year, month)
    curr_df["prediction"] = model.predict(curr_df[FEATURE_COLUMNS])

    full_mae = float(mean_absolute_error(curr_df[TARGET_COL], curr_df["prediction"]))
    full_rmse = float(np.sqrt(mean_squared_error(curr_df[TARGET_COL], curr_df["prediction"])))

    ref_sample = (
        ref_df.sample(n=max_rows, random_state=42) if len(ref_df) > max_rows else ref_df
    )
    curr_sample = (
        curr_df.sample(n=max_rows, random_state=42) if len(curr_df) > max_rows else curr_df
    )

    column_mapping = build_column_mapping()
    timestamp = datetime(year, month, 1, 0, 0)
    tags = [f"{year}-{month:02d}", model_tag]

    report = Report(
        metrics=[DataDriftPreset(), RegressionPreset(), TargetDriftPreset()],
        timestamp=timestamp,
        tags=tags,
    )
    report.run(
        reference_data=ref_sample,
        current_data=curr_sample,
        column_mapping=column_mapping,
    )

    suite = TestSuite(
        tests=[
            TestValueMAE(lte=mae_threshold),
            TestShareOfDriftedColumns(columns=DRIFT_FEATURES, lt=0.5),
        ],
        timestamp=timestamp,
        tags=tags,
    )
    suite.run(
        reference_data=ref_sample,
        current_data=curr_sample,
        column_mapping=column_mapping,
    )

    workspace.add_report(project.id, report)
    workspace.add_test_suite(project.id, suite)

    sample_mae = float(mean_absolute_error(curr_sample[TARGET_COL], curr_sample["prediction"]))
    suite_summary = suite.as_dict()["summary"]
    all_passed = bool(suite_summary["all_passed"])
    retrain_needed = (not all_passed) or (full_mae > mae_threshold)

    summary = {
        "period": f"{year}-{month:02d}",
        "model_tag": model_tag,
        "row_count": len(curr_df),
        "mae_sec": round(full_mae, 2),
        "sample_mae_sec": round(sample_mae, 2),
        "rmse_sec": round(full_rmse, 2),
        "mae_threshold": mae_threshold,
        "all_tests_passed": all_passed,
        "retrain_recommended": retrain_needed,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "report.html"
        report.save_html(str(html_path))
        upload_bytes_to_minio(
            minio_client,
            f"monitoring/{year}-{month:02d}/report.html",
            html_path.read_bytes(),
            "text/html",
        )

    upload_bytes_to_minio(
        minio_client,
        f"monitoring/{year}-{month:02d}/summary.json",
        json.dumps(summary, indent=2).encode("utf-8"),
        "application/json",
    )
    logger.info(
        "%d-%02d: MAE=%.1fs RMSE=%.1fs passed=%s retrain=%s",
        year,
        month,
        full_mae,
        full_rmse,
        all_passed,
        retrain_needed,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently monitoring on monthly trips")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--months", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9, 10])
    parser.add_argument("--max-rows", type=int, default=20000)
    parser.add_argument("--mae-max-ratio", type=float, default=1.20)
    parser.add_argument("--fail-on-drift", action="store_true")
    args = parser.parse_args()

    configure_mlflow()
    minio_client = get_minio_client()
    model, model_tag, ref_df = get_production_model_and_reference()
    ref_mae = float(mean_absolute_error(ref_df[TARGET_COL], ref_df["prediction"]))
    mae_threshold = round(ref_mae * args.mae_max_ratio, 2)
    logger.info(
        "Reference MAE=%.1fs threshold=%.1fs (ratio=%.2f)",
        ref_mae,
        mae_threshold,
        args.mae_max_ratio,
    )

    workspace = Workspace.create(EVIDENTLY_WORKSPACE_DIR)
    project = get_or_create_project(workspace, EVIDENTLY_PROJECT_NAME)

    results: List[Dict[str, object]] = []
    for month in args.months:
        res = evaluate_month(
            minio_client=minio_client,
            workspace=workspace,
            project=project,
            model=model,
            model_tag=model_tag,
            ref_df=ref_df,
            year=args.year,
            month=month,
            max_rows=args.max_rows,
            mae_threshold=mae_threshold,
        )
        results.append(res)

    failed_months = [r["period"] for r in results if r["retrain_recommended"]]
    logger.info("Monitoring finished. Retrain recommended for months: %s", failed_months)
    if args.fail_on_drift and failed_months:
        sys.exit(1)


if __name__ == "__main__":
    main()