import argparse
import io
import json
import logging
from minio import Minio
import numpy as np
import pandas as pd

from hsl_citybike.config import (
    DATA_BUCKET,
    MAX_DISTANCE_M,
    MAX_DURATION_SEC,
    MIN_DISTANCE_M,
    MIN_DURATION_SEC,
    TARGET_COL,
)
from hsl_citybike.data.ingest import get_minio_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_RAW_COLUMNS = {
    "Departure",
    "Return",
    "Departure station id",
    "Return station id",
    "Covered distance (m)",
    "Duration (sec.)",
}

FEATURE_COLUMNS = [
    "dep_station_id",
    "ret_station_id",
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "dep_lat",
    "dep_lon",
    "ret_lat",
    "ret_lon",
    "haversine_distance_m",
    "is_round_trip",
]

def load_stations_from_minio(client: Minio) -> pd.DataFrame:
    obj = client.get_object(DATA_BUCKET, "raw/stations/station_information.json")
    try:
        payload = json.loads(obj.read().decode("utf-8"))
    finally:
        obj.close()
        obj.release_conn()

    stations = pd.DataFrame(payload["data"]["stations"])
    stations["station_id"] = stations["station_id"].astype(str).str.strip().str.zfill(3)
    return stations[["station_id", "lat", "lon"]].drop_duplicates(subset=["station_id"])


def load_raw_trips_from_minio(client: Minio, year: int, month: int) -> pd.DataFrame:
    object_name = f"raw/trips/{year}-{month:02d}.csv"
    obj = client.get_object(DATA_BUCKET, object_name)
    try:
        raw_bytes = obj.read()
    finally:
        obj.close()
        obj.release_conn()

    return pd.read_csv(
        io.BytesIO(raw_bytes),
        encoding="utf-8-sig",
        dtype={"Departure station id": str, "Return station id": str},
    )

def validate_raw_trips(df: pd.DataFrame) -> None:
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required raw columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Raw trip dataframe is empty")

def haversine_meters(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    earth_radius_m = 6371000.0
    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    dlat = lat2_rad - lat1_rad
    dlon = np.radians(lon2 - lon1)

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    return earth_radius_m * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def decompose_datetime(df: pd.DataFrame, dt_col: str) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out[dt_col], format="ISO8601", errors="coerce")
    out["hour"] = dt.dt.hour
    out["day_of_week"] = dt.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = dt.dt.month
    return out

def build_features(df: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dep_station_id"] = out["Departure station id"].astype(str).str.strip().str.zfill(3)
    out["ret_station_id"] = out["Return station id"].astype(str).str.strip().str.zfill(3)

    out = decompose_datetime(out, "Departure")

    dep_coords = stations.rename(
        columns={"station_id": "dep_station_id", "lat": "dep_lat", "lon": "dep_lon"}
    )
    ret_coords = stations.rename(
        columns={"station_id": "ret_station_id", "lat": "ret_lat", "lon": "ret_lon"}
    )
    out = out.merge(dep_coords, on="dep_station_id", how="left")
    out = out.merge(ret_coords, on="ret_station_id", how="left")

    out["haversine_distance_m"] = haversine_meters(
        out["dep_lat"].to_numpy(),
        out["dep_lon"].to_numpy(),
        out["ret_lat"].to_numpy(),
        out["ret_lon"].to_numpy(),
    )
    out["is_round_trip"] = (out["dep_station_id"] == out["ret_station_id"]).astype(int)
    return out

def clean_and_transform(raw_df: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    validate_raw_trips(raw_df)

    df = raw_df.copy()
    df[TARGET_COL] = pd.to_numeric(df["Duration (sec.)"], errors="coerce")
    covered_dist = pd.to_numeric(df["Covered distance (m)"], errors="coerce")

    valid_mask = (
        df[TARGET_COL].between(MIN_DURATION_SEC, MAX_DURATION_SEC)
        & covered_dist.between(MIN_DISTANCE_M, MAX_DISTANCE_M)
    )
    df = df.loc[valid_mask].copy()

    # Build model features without Return timestamp or Covered distance to avoid leakage
    df = build_features(df, stations)

    keep_cols = FEATURE_COLUMNS + [TARGET_COL]
    df = df[keep_cols].dropna().reset_index(drop=True)

    df["dep_station_id"] = df["dep_station_id"].astype(int)
    df["ret_station_id"] = df["ret_station_id"].astype(int)
    df["hour"] = df["hour"].astype(int)
    df["day_of_week"] = df["day_of_week"].astype(int)
    df["month"] = df["month"].astype(int)

    validate_processed_trips(df)
    return df


def validate_processed_trips(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Processed dataframe is empty after cleaning")
    if df.isna().any().any():
        raise ValueError("Processed dataframe still contains NaN values")
    if not df[TARGET_COL].between(MIN_DURATION_SEC, MAX_DURATION_SEC).all():
        raise ValueError("Target values outside configured bounds")


def save_parquet_to_minio(client: Minio, df: pd.DataFrame, year: int, month: int) -> None:
    object_name = f"processed/trips/{year}-{month:02d}.parquet"
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False, engine="pyarrow")
    payload = buffer.getvalue()

    client.put_object(
        bucket_name=DATA_BUCKET,
        object_name=object_name,
        data=io.BytesIO(payload),
        length=len(payload),
        content_type="application/octet-stream",
    )
    logger.info("Saved %s (%d rows, %d bytes)", object_name, len(df), len(payload))


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess HSL city bike trips to Parquet")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--months", type=int, nargs="+", required=True)
    args = parser.parse_args()

    client = get_minio_client()
    stations = load_stations_from_minio(client)
    logger.info("Loaded %d stations", len(stations))

    for month in args.months:
        raw_df = load_raw_trips_from_minio(client, args.year, month)
        processed_df = clean_and_transform(raw_df, stations)
        logger.info(
            "%d-%02d: %d raw rows -> %d clean rows",
            args.year,
            month,
            len(raw_df),
            len(processed_df),
        )
        save_parquet_to_minio(client, processed_df, args.year, month)


if __name__ == "__main__":
    main()