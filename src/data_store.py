"""Cached read-only dataset & GeoJSON loader for fast API responses."""

from functools import lru_cache
import json
from pathlib import Path
import pandas as pd

from config import DEMO_DATA_DIR, EXTERNAL_DATA_DIR, PROCESSED_DATA_DIR


@lru_cache(maxsize=24)
def load_parquet_cached(path_str: str) -> pd.DataFrame:
    """Load a Parquet dataset once per worker process."""
    return pd.read_parquet(path_str)


def get_processed_df(filename: str) -> pd.DataFrame:
    return load_parquet_cached(str(PROCESSED_DATA_DIR / filename))


def get_demo_df(filename: str) -> pd.DataFrame:
    return load_parquet_cached(str(DEMO_DATA_DIR / filename))


@lru_cache(maxsize=12)
def get_ward_geojson(city_id: str):
    """Load and cache municipal ward GeoJSON if present."""
    path = EXTERNAL_DATA_DIR / f"{city_id}_wards.geojson"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
