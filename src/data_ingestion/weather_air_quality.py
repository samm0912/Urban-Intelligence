"""Real-world meteorology and air quality ingestion via Open-Meteo Archive & Air Quality APIs."""

from datetime import date, timedelta
import time
from typing import Any
import pandas as pd

from config import CITIES, RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils import fetch_json_cached, compute_cpcb_indian_aqi


WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FORECAST_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_city_daily_weather(city_id: str, start_date: str = "2023-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    """Fetch real daily historical weather for a city from Open-Meteo ERA5 Archive."""
    city = CITIES[city_id]
    params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join([
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "apparent_temperature_mean",
            "precipitation_sum",
            "rain_sum",
            "wind_speed_10m_max",
            "shortwave_radiation_sum",
            "relative_humidity_2m_mean",
            "surface_pressure_mean",
        ]),
        "timezone": city["timezone"],
    }
    payload = fetch_json_cached(WEATHER_ARCHIVE_URL, params=params, cache_key=f"om_daily_wx_{city_id}_{start_date}_{end_date}")
    daily = payload.get("daily", {})
    df = pd.DataFrame(daily)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["time"])
    df.drop(columns=["time"], inplace=True)
    df["city_id"] = city_id
    df["city_name"] = city["name"]
    df["source"] = "Open-Meteo ERA5 Archive"
    df["geo_resolution"] = "City (~11-25 km ERA5 grid)"
    return df


def fetch_zone_daily_air_quality(city_id: str, start_date: str = "2024-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    """Fetch real hourly air quality for every zone in a city and aggregate to daily + peak stats."""
    city = CITIES[city_id]
    zone_frames = []
    for zone in city["zones"]:
        params = {
            "latitude": zone["lat"],
            "longitude": zone["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join([
                "pm10",
                "pm2_5",
                "carbon_monoxide",
                "nitrogen_dioxide",
                "sulphur_dioxide",
                "ozone",
                "dust",
                "european_aqi",
                "us_aqi",
            ]),
            "timezone": city["timezone"],
        }
        payload = fetch_json_cached(
            AIR_QUALITY_URL,
            params=params,
            cache_key=f"om_aq_{city_id}_{zone['id']}_{start_date}_{end_date}",
        )
        time.sleep(0.5)
        hourly = payload.get("hourly", {})
        hdf = pd.DataFrame(hourly)
        if hdf.empty:
            continue
        hdf["datetime"] = pd.to_datetime(hdf["time"])
        hdf["date"] = hdf["datetime"].dt.floor("D")
        hdf["city_id"] = city_id
        hdf["city_name"] = city["name"]
        hdf["zone_id"] = zone["id"]
        hdf["zone_name"] = zone["name"]
        hdf["zone_type"] = zone["type"]
        hdf["lat"] = zone["lat"]
        hdf["lon"] = zone["lon"]

        # Aggregate hourly to daily mean & max for modeling & anomaly detection
        agg = hdf.groupby(["city_id", "city_name", "zone_id", "zone_name", "zone_type", "lat", "lon", "date"], as_index=False).agg(
            pm2_5=("pm2_5", "mean"),
            pm2_5_max=("pm2_5", "max"),
            pm10=("pm10", "mean"),
            pm10_max=("pm10", "max"),
            no2=("nitrogen_dioxide", "mean"),
            so2=("sulphur_dioxide", "mean"),
            co_ug_m3=("carbon_monoxide", "mean"),
            o3=("ozone", "mean"),
            dust=("dust", "mean"),
            european_aqi=("european_aqi", "mean"),
            us_aqi=("us_aqi", "mean"),
        )
        # Convert CO from ug/m3 to mg/m3 for official CPCB sub-index calculation
        co_mg = agg["co_ug_m3"].fillna(0.0) / 1000.0
        aqi_pairs = [
            compute_cpcb_indian_aqi(r.pm2_5, r.pm10, r.no2, r.so2, cmg, r.o3)
            for r, cmg in zip(agg.itertuples(index=False), co_mg)
        ]
        agg["indian_aqi"] = [p[0] for p in aqi_pairs]
        agg["aqi_category"] = [p[1] for p in aqi_pairs]
        zone_frames.append(agg)

    if not zone_frames:
        return pd.DataFrame()
    out = pd.concat(zone_frames, ignore_index=True)
    out["source"] = "Open-Meteo Air Quality API (CAMS)"
    out["geo_resolution"] = "Sub-city ~0.1 deg (~11 km CAMS grid)"
    return out


def fetch_live_forecast(city_id: str, days: int = 7) -> dict[str, Any]:
    """Fetch live 7-day weather and air quality forecast for a city."""
    city = CITIES[city_id]
    wx_params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,relative_humidity_2m_mean",
        "forecast_days": days,
        "timezone": city["timezone"],
    }
    aq_params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "hourly": "pm2_5,pm10,nitrogen_dioxide,ozone,us_aqi",
        "forecast_days": min(days, 5),
        "timezone": city["timezone"],
    }
    wx = fetch_json_cached(FORECAST_WEATHER_URL, params=wx_params, ttl_seconds=3600, cache_key=f"live_wx_fc_{city_id}_{date.today()}")
    aq = fetch_json_cached(AIR_QUALITY_URL, params=aq_params, ttl_seconds=3600, cache_key=f"live_aq_fc_{city_id}_{date.today()}")
    return {"weather": wx.get("daily", {}), "air_quality": aq.get("hourly", {})}


def ingest_all_weather_and_air_quality() -> dict[str, pd.DataFrame]:
    """Ingest weather and air quality across all configured cities and persist to raw/processed."""
    wx_frames = []
    aq_frames = []
    for city_id in CITIES:
        wx_df = fetch_city_daily_weather(city_id)
        if not wx_df.empty:
            wx_frames.append(wx_df)
        aq_df = fetch_zone_daily_air_quality(city_id)
        if not aq_df.empty:
            aq_frames.append(aq_df)

    all_wx = pd.concat(wx_frames, ignore_index=True) if wx_frames else pd.DataFrame()
    all_aq = pd.concat(aq_frames, ignore_index=True) if aq_frames else pd.DataFrame()

    if not all_wx.empty:
        all_wx.to_csv(RAW_DATA_DIR / "weather_daily_raw.csv", index=False)
        # Clean & standardize
        clean_wx = all_wx.drop_duplicates(subset=["city_id", "date"]).sort_values(["city_id", "date"])
        num_cols = clean_wx.select_dtypes(include="number").columns
        clean_wx[num_cols] = clean_wx.groupby("city_id")[num_cols].transform(lambda s: s.ffill().bfill())
        clean_wx.to_parquet(PROCESSED_DATA_DIR / "weather_daily.parquet", index=False)
        clean_wx.to_csv(PROCESSED_DATA_DIR / "weather_daily.csv", index=False)

    if not all_aq.empty:
        all_aq.to_csv(RAW_DATA_DIR / "air_quality_zone_daily_raw.csv", index=False)
        clean_aq = all_aq.drop_duplicates(subset=["city_id", "zone_id", "date"]).sort_values(["city_id", "zone_id", "date"])
        num_cols = clean_aq.select_dtypes(include="number").columns
        clean_aq[num_cols] = clean_aq.groupby(["city_id", "zone_id"])[num_cols].transform(lambda s: s.ffill().bfill())
        # Merge city weather features for ML correlation & forecasting
        if not all_wx.empty:
            wx_merge = pd.read_parquet(PROCESSED_DATA_DIR / "weather_daily.parquet")[
                ["city_id", "date", "temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum", "wind_speed_10m_max", "surface_pressure_mean"]
            ]
            clean_aq = clean_aq.merge(wx_merge, on=["city_id", "date"], how="left")
        clean_aq.to_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet", index=False)
        clean_aq.to_csv(PROCESSED_DATA_DIR / "air_quality_zone_daily.csv", index=False)

    return {"weather": all_wx, "air_quality": all_aq}
