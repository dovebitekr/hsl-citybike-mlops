# Download HSL city bike trip CSVs and station metadata into MinIO.
import argparse
import io
import logging
from minio import Minio
from minio.error import S3Error
import requests

from hsl_citybike.config import (
    DATA_BUCKET,
    HSL_GBFS_URL,
    HSL_TRIPS_BASE_URL,
    MINIO_ACCESS_KEY,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

def get_minio_client() -> Minio:
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )

def object_exists(client: Minio, bucket: str, object_name: str) -> bool:
    try:
        client.stat_object(bucket, object_name)
        return True
    except S3Error as exc:
        if exc.code in {"NoSuchKey", "NoSuchObject"}:
            return False
        raise
    
def ingest_month(client: Minio, year: int, month: int, force: bool = False) -> bool:
    object_name = f"raw/trips/{year}-{month:02d}.csv"
    if not force and object_exists(client, DATA_BUCKET, object_name):
        logger.info("Skipping %s because it already exists in MinIO", object_name)
        return True
    url = f"{HSL_TRIPS_BASE_URL}/od-trips-{year}/{year}-{month:02d}.csv"
    logger.info("Fetching %s", url)
    response = requests.get(url, timeout=60)
    if response.status_code == 404:
        logger.warning("No trip file published yet at %s", url)
        return False
    response.raise_for_status()
    payload = response.content
    client.put_object(
        bucket_name=DATA_BUCKET,
        object_name=object_name,
        data=io.BytesIO(payload),
        length=len(payload),
        content_type="text/csv",
    )
    logger.info("Uploaded %s (%d bytes)", object_name, len(payload))
    return True

def ingest_stations(client: Minio) -> None:
    gbfs = requests.get(HSL_GBFS_URL, timeout=30)
    gbfs.raise_for_status()
    feeds = gbfs.json()["data"]["en"]["feeds"]
    station_url = next(f["url"] for f in feeds if f["name"] == "station_information")
    resp = requests.get(station_url, timeout=30)
    resp.raise_for_status()
    stations = resp.json().get("data", {}).get("stations", [])
    if not stations:
        raise ValueError("GBFS station_information returned an empty station list")
    object_name = "raw/stations/station_information.json"
    payload = resp.content
    client.put_object(
        bucket_name=DATA_BUCKET,
        object_name=object_name,
        data=io.BytesIO(payload),
        length=len(payload),
        content_type="application/json",
    )
    logger.info("Uploaded %s (%d bytes)", object_name, len(payload))

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest HSL city bike data into MinIO")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--months", type=int, nargs="+", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-stations", action="store_true")
    args = parser.parse_args()
    client = get_minio_client()
    if not client.bucket_exists(DATA_BUCKET):
        client.make_bucket(DATA_BUCKET)
    if args.include_stations:
        ingest_stations(client)
    for month in args.months:
        ingest_month(client, args.year, month, force=args.force)
if __name__ == "__main__":
    main()