"""Shared utilities for caching, logging, CPCB AQI calculation, and geospatial helpers."""

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import requests

from config import CACHE_DIR, Config


def fetch_json_cached(
    url: str,
    params: Optional[dict[str, Any]] = None,
    cache_key: Optional[str] = None,
    ttl_seconds: int = Config.CACHE_TTL_SECONDS,
    timeout: int = 30,
    method: str = "GET",
    data: Optional[dict[str, Any]] = None,
    retries: int = 2,
) -> Any:
    """Fetch JSON from an HTTP endpoint with disk caching."""
    raw_key = cache_key or f"{method}:{url}:{json.dumps(params or {}, sort_keys=True)}:{json.dumps(data or {}, sort_keys=True)}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]
    cache_path = CACHE_DIR / f"{digest}.json"

    if cache_path.exists():
        age = time.time() - cache_path.stat().st_mtime
        if age <= ttl_seconds:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

    headers = {
        "User-Agent": "UrbanIntelligence/1.0",
        "Accept": "application/json",
    }
    last_exc = RuntimeError("Request failed")
    for attempt in range(retries):
        try:
            if method.upper() == "POST":
                resp = requests.post(url, params=params, data=data, headers=headers, timeout=timeout)
            else:
                resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 502, 503, 504):
                last_exc = RuntimeError(f"HTTP {resp.status_code} from {url}")
                wait_s = int(resp.headers.get("Retry-After", 12 * (attempt + 1)))
                time.sleep(min(wait_s, 45))
                continue
            resp.raise_for_status()
            payload = resp.json()
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            return payload
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5)

    # Stale cache fallback if network is unreachable
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise last_exc


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _sub_index(val: float, breakpoints: list[tuple[float, float, float, float]]) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return 0.0
    val = max(0.0, float(val))
    for clo, chi, ilo, ihi in breakpoints:
        if val <= chi:
            return ilo + ((ihi - ilo) / (chi - clo)) * (val - clo)
    return 500.0


def compute_cpcb_indian_aqi(
    pm25: float,
    pm10: float,
    no2: float = 0.0,
    so2: float = 0.0,
    co_mg_m3: float = 0.0,
    o3: float = 0.0,
) -> tuple[float, str]:
    """
    Compute official CPCB National Air Quality Index (NAQI) from pollutant concentrations.
    Breakpoints per Central Pollution Control Board (India) standards.
    Returns (aqi_value, category_label).
    """
    pm25_bp = [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300), (120, 250, 301, 400), (250, 500, 401, 500)]
    pm10_bp = [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300), (350, 430, 301, 400), (430, 600, 401, 500)]
    no2_bp = [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300), (280, 400, 301, 400), (400, 800, 401, 500)]
    so2_bp = [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200), (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2500, 401, 500)]
    co_bp = [(0, 1.0, 0, 50), (1.0, 2.0, 51, 100), (2.0, 10.0, 101, 200), (10.0, 17.0, 201, 300), (17.0, 34.0, 301, 400), (34.0, 50.0, 401, 500)]
    o3_bp = [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200), (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500)]

    sub_indices = [
        _sub_index(pm25, pm25_bp),
        _sub_index(pm10, pm10_bp),
        _sub_index(no2, no2_bp),
        _sub_index(so2, so2_bp),
        _sub_index(co_mg_m3, co_bp),
        _sub_index(o3, o3_bp),
    ]
    aqi = round(max(sub_indices), 1)

    if aqi <= 50:
        cat = "Good"
    elif aqi <= 100:
        cat = "Satisfactory"
    elif aqi <= 200:
        cat = "Moderate"
    elif aqi <= 300:
        cat = "Poor"
    elif aqi <= 400:
        cat = "Very Poor"
    else:
        cat = "Severe"
    return aqi, cat
