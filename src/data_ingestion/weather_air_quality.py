"""Real-time and historical meteorology & air quality ingestion via Open-Meteo APIs."""

from datetime import date, timedelta
import time
from typing import Any
import pandas as pd

from config import CITIES, RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils import fetch_json_cached, compute_cpcb_indian_aqi


WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FORECAST_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def _archive_end_date() -> str:
    return (date.today() - timedelta(days=1)).isoformat()


def fetch_city_daily_weather(city_id: str, start_date: str = "2023-01-01", end_date: str | None = None) -> pd.DataFrame:
    """Fetch real daily historical weather for a city from Open-Meteo ERA5 Archive."""
    end_date = end_date or _archive_end_date()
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
    payload = fetch_json_cached(WEATHER_ARCHIVE_URL, params=params, cache_key=f"om_daily_wx_v2_{city_id}_{start_date}_{end_date}")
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


def fetch_zone_daily_air_quality(city_id: str, start_date: str = "2024-06-01", end_date: str | None = None) -> pd.DataFrame:
    """Fetch real hourly air quality across all zones in a city in clean 5-zone batches."""
    end_date = end_date or _archive_end_date()
    city = CITIES[city_id]
    zones = city["zones"]
    zone_frames = []

    for start_idx in range(0, len(zones), 5):
        chunk = zones[start_idx:start_idx + 5]
        params = {
            "latitude": ",".join(str(z["lat"]) for z in chunk),
            "longitude": ",".join(str(z["lon"]) for z in chunk),
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,dust,european_aqi,us_aqi",
            "timezone": city["timezone"],
        }
        payload = fetch_json_cached(
            AIR_QUALITY_URL,
            params=params,
            cache_key=f"om_aq_chunk_{city_id}_{start_idx}_{len(chunk)}_{start_date}_{end_date}",
            timeout=60,
            retries=4,
        )
        time.sleep(2.5)

        payload_list = payload if isinstance(payload, list) else [payload]
        for zone, z_payload in zip(chunk, payload_list):
            hourly = z_payload.get("hourly", {})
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


def fetch_realtime_city_telemetry(city_id: str) -> dict[str, Any]:
    """Fetch live real-time weather & air quality conditions right now (15-min cache)."""
    city = CITIES[city_id]
    try:
        wx = fetch_json_cached(
            FORECAST_WEATHER_URL,
            params={
                "latitude": city["lat"],
                "longitude": city["lon"],
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,wind_speed_10m,surface_pressure",
                "timezone": city["timezone"],
            },
            ttl_seconds=900,
            cache_key=f"rt_wx_{city_id}",
            timeout=10,
            retries=1,
        ).get("current", {})
        aq = fetch_json_cached(
            AIR_QUALITY_URL,
            params={
                "latitude": city["lat"],
                "longitude": city["lon"],
                "current": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi",
                "timezone": city["timezone"],
            },
            ttl_seconds=900,
            cache_key=f"rt_aq_{city_id}",
            timeout=10,
            retries=1,
        ).get("current", {})
        pm25 = float(aq.get("pm2_5", 0) or 0)
        pm10 = float(aq.get("pm10", 0) or 0)
        no2 = float(aq.get("nitrogen_dioxide", 0) or 0)
        so2 = float(aq.get("sulphur_dioxide", 0) or 0)
        co_mg = float(aq.get("carbon_monoxide", 0) or 0) / 1000.0
        o3 = float(aq.get("ozone", 0) or 0)
        indian_aqi, aqi_cat = compute_cpcb_indian_aqi(pm25, pm10, no2, so2, co_mg, o3)
        return {
            "status": "live",
            "city_id": city_id,
            "city_name": city["name"],
            "observed_at": aq.get("time") or wx.get("time") or "Latest",
            "temperature_c": wx.get("temperature_2m"),
            "apparent_temp_c": wx.get("apparent_temperature"),
            "humidity_pct": wx.get("relative_humidity_2m"),
            "wind_kmh": wx.get("wind_speed_10m"),
            "precipitation_mm": wx.get("precipitation"),
            "pm2_5": round(pm25, 1),
            "pm10": round(pm10, 1),
            "no2": round(no2, 1),
            "o3": round(o3, 1),
            "indian_aqi": indian_aqi,
            "aqi_category": aqi_cat,
            "source": "Open-Meteo Live Weather & CAMS Air Quality API",
        }
    except Exception:
        # Clean offline fallback from latest processed record
        aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
        c_aq = aq_df[aq_df["city_id"] == city_id].sort_values("date").iloc[-1]
        return {
            "status": "cached_snapshot",
            "city_id": city_id,
            "city_name": city["name"],
            "observed_at": str(pd.to_datetime(c_aq["date"]).date()),
            "temperature_c": round(float(c_aq.get("temperature_2m_mean", 26.0)), 1),
            "humidity_pct": round(float(c_aq.get("relative_humidity_2m_mean", 60.0)), 1),
            "wind_kmh": round(float(c_aq.get("wind_speed_10m_max", 10.0)), 1),
            "precipitation_mm": round(float(c_aq.get("precipitation_sum", 0.0)), 1),
            "pm2_5": round(float(c_aq["pm2_5"]), 1),
            "pm10": round(float(c_aq["pm10"]), 1),
            "no2": round(float(c_aq["no2"]), 1),
            "o3": round(float(c_aq["o3"]), 1),
            "indian_aqi": round(float(c_aq["indian_aqi"]), 1),
            "aqi_category": str(c_aq["aqi_category"]),
            "source": "Latest Cached Open-Meteo Snapshot",
        }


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
        if not all_wx.empty:
            wx_merge = pd.read_parquet(PROCESSED_DATA_DIR / "weather_daily.parquet")[
                ["city_id", "date", "temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum", "wind_speed_10m_max", "surface_pressure_mean"]
            ]
            clean_aq = clean_aq.merge(wx_merge, on=["city_id", "date"], how="left")
            wx_cols = ["temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum", "wind_speed_10m_max", "surface_pressure_mean"]
            clean_aq[wx_cols] = clean_aq.groupby("city_id")[wx_cols].transform(lambda s: s.ffill().bfill())
        clean_aq.to_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet", index=False)
        clean_aq.to_csv(PROCESSED_DATA_DIR / "air_quality_zone_daily.csv", index=False)

    return {"weather": all_wx, "air_quality": all_aq}
