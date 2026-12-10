"""Domain Analytics & Live ML Prediction APIs: Traffic, Environment, Safety, Water, Energy, Growth, Accessibility."""

from flask import Blueprint, jsonify, request
import numpy as np
import pandas as pd

from config import CITIES, DEFAULT_CITY_ID, DEMO_DATA_DIR, PROCESSED_DATA_DIR
from src.prediction.predictor import (
    predict_accident_risk,
    predict_air_quality,
    predict_electricity_demand,
    predict_traffic,
    predict_water_demand,
)

api_domains_bp = Blueprint("api_domains", __name__, url_prefix="/api")


def _city_arg() -> str:
    cid = request.args.get("city", DEFAULT_CITY_ID)
    return cid if cid in CITIES else DEFAULT_CITY_ID


def _filter_dates(df: pd.DataFrame) -> pd.DataFrame:
    start = request.args.get("start_date")
    end = request.args.get("end_date")
    if "date" in df.columns:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        if start:
            df = df[df["date"] >= pd.to_datetime(start)]
        if end:
            df = df[df["date"] <= pd.to_datetime(end)]
    return df


@api_domains_bp.route("/traffic/analytics")
def traffic_analytics():
    city_id = _city_arg()
    zone_id = request.args.get("zone", "all")
    df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    c_df = _filter_dates(df[df["city_id"] == city_id])
    if zone_id != "all":
        c_df = c_df[c_df["zone_id"] == zone_id]

    hourly = c_df.groupby("hour", as_index=False).agg(
        avg_volume=("traffic_volume", "mean"),
        avg_vc=("vc_ratio", "mean"),
    ).round(2)

    by_zone = df[df["city_id"] == city_id].groupby(["zone_id", "zone_name", "lat", "lon"], as_index=False).agg(
        avg_volume=("traffic_volume", "mean"),
        peak_vc=("vc_ratio", "max"),
        mean_vc=("vc_ratio", "mean"),
    ).round(3)

    cong_counts = c_df["congestion_level"].value_counts().to_dict()
    daily_trend = c_df.groupby("date", as_index=False)["traffic_volume"].mean().tail(90)
    daily_trend["date"] = daily_trend["date"].dt.strftime("%Y-%m-%d")

    return jsonify({
        "city_id": city_id,
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real ERA5 weather & OSM road capacity)",
        "hourly_pattern": hourly.to_dict(orient="records"),
        "zone_hotspots": by_zone.to_dict(orient="records"),
        "congestion_distribution": cong_counts,
        "daily_trend": daily_trend.round(1).to_dict(orient="records"),
    })


@api_domains_bp.route("/traffic/predict", methods=["POST"])
def traffic_predict():
    body = request.get_json(force=True) or {}
    city_id = body.get("city_id", DEFAULT_CITY_ID)
    zone_id = body.get("zone_id", CITIES[city_id]["zones"][0]["id"])
    return jsonify(predict_traffic(
        city_id=city_id,
        zone_id=zone_id,
        hour=int(body.get("hour", 18)),
        day_of_week=int(body.get("day_of_week", 2)),
        is_holiday=int(body.get("is_holiday", 0)),
        temp_c=float(body.get("temp_c", 28.0)),
        precip_mm=float(body.get("precip_mm", 0.0)),
    ))


@api_domains_bp.route("/environment/analytics")
def environment_analytics():
    city_id = _city_arg()
    zone_id = request.args.get("zone", "all")
    df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    c_df = _filter_dates(df[df["city_id"] == city_id])
    if zone_id != "all":
        c_df = c_df[c_df["zone_id"] == zone_id]

    daily = c_df.groupby("date", as_index=False).agg(
        pm2_5=("pm2_5", "mean"),
        pm10=("pm10", "mean"),
        no2=("no2", "mean"),
        o3=("o3", "mean"),
        indian_aqi=("indian_aqi", "mean"),
        temp=("temperature_2m_mean", "mean"),
        humidity=("relative_humidity_2m_mean", "mean"),
        wind=("wind_speed_10m_max", "mean"),
    ).tail(180)
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")

    zone_summary = df[df["city_id"] == city_id].groupby(["zone_id", "zone_name", "lat", "lon"], as_index=False).agg(
        mean_pm25=("pm2_5", "mean"),
        mean_pm10=("pm10", "mean"),
        mean_no2=("no2", "mean"),
        mean_aqi=("indian_aqi", "mean"),
        max_aqi=("indian_aqi", "max"),
    ).round(2)

    corr_cols = ["pm2_5", "pm10", "no2", "o3", "indian_aqi", "temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum", "wind_speed_10m_max"]
    corr_df = c_df[corr_cols].dropna()
    corr_matrix = corr_df.corr().round(3).to_dict() if not corr_df.empty else {}

    cat_dist = c_df["aqi_category"].value_counts().to_dict()

    return jsonify({
        "city_id": city_id,
        "provenance": "REAL_API (Open-Meteo CAMS ~11 km grid + ERA5 Weather)",
        "daily_series": daily.round(2).to_dict(orient="records"),
        "zone_summary": zone_summary.to_dict(orient="records"),
        "category_distribution": cat_dist,
        "correlation_matrix": corr_matrix,
    })


@api_domains_bp.route("/environment/predict", methods=["POST"])
def environment_predict():
    body = request.get_json(force=True) or {}
    city_id = body.get("city_id", DEFAULT_CITY_ID)
    zone_id = body.get("zone_id", CITIES[city_id]["zones"][0]["id"])
    return jsonify(predict_air_quality(
        city_id=city_id,
        zone_id=zone_id,
        pm25_now=float(body.get("pm25_now", 45.0)),
        pm10_now=float(body.get("pm10_now", 85.0)),
        no2_now=float(body.get("no2_now", 30.0)),
        temp_c=float(body.get("temp_c", 28.0)),
        humidity_pct=float(body.get("humidity_pct", 60.0)),
        precip_mm=float(body.get("precip_mm", 0.0)),
        wind_kmh=float(body.get("wind_kmh", 12.0)),
    ))


@api_domains_bp.route("/safety/analytics")
def safety_analytics():
    city_id = _city_arg()
    df = pd.read_parquet(DEMO_DATA_DIR / "road_accidents_demo.parquet")
    c_df = df[df["city_id"] == city_id]

    by_road = c_df.groupby("road_type", as_index=False).agg(
        segments=("road_name", "count"),
        mean_risk=("accident_risk_score", "mean"),
        total_hist_accidents=("historical_accident_count", "sum"),
    ).round(3)

    by_lighting = c_df.groupby("lighting_condition", as_index=False).agg(
        mean_risk=("accident_risk_score", "mean"),
        high_risk_count=("accident_risk_class", lambda s: int((s == "High").sum())),
    ).round(3)

    by_weather = c_df.groupby("weather_condition", as_index=False).agg(
        mean_risk=("accident_risk_score", "mean"),
        high_risk_count=("accident_risk_class", lambda s: int((s == "High").sum())),
    ).round(3)

    hotspots = c_df.sort_values("accident_risk_score", ascending=False).head(80)[
        ["road_name", "road_type", "lighting_condition", "weather_condition", "lanes", "historical_accident_count", "accident_risk_score", "accident_risk_class", "lat", "lon"]
    ]

    return jsonify({
        "city_id": city_id,
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real OSM road segments)",
        "risk_distribution": c_df["accident_risk_class"].value_counts().to_dict(),
        "by_road_type": by_road.to_dict(orient="records"),
        "by_lighting": by_lighting.to_dict(orient="records"),
        "by_weather": by_weather.to_dict(orient="records"),
        "hotspots": hotspots.to_dict(orient="records"),
    })


@api_domains_bp.route("/safety/predict", methods=["POST"])
def safety_predict():
    body = request.get_json(force=True) or {}
    return jsonify(predict_accident_risk(
        city_id=body.get("city_id", DEFAULT_CITY_ID),
        road_type=body.get("road_type", "primary"),
        lanes=int(body.get("lanes", 4)),
        speed_limit_kmh=int(body.get("speed_limit_kmh", 50)),
        junction_density=float(body.get("junction_density", 5.0)),
        lighting_condition=body.get("lighting_condition", "Dark - Unlit"),
        weather_condition=body.get("weather_condition", "Rainy"),
        hour=int(body.get("hour", 21)),
    ))


@api_domains_bp.route("/water/analytics")
def water_analytics():
    city_id = _city_arg()
    df = pd.read_parquet(DEMO_DATA_DIR / "water_demand_daily_demo.parquet")
    c_df = _filter_dates(df[df["city_id"] == city_id]).tail(240)
    c_df["date_str"] = c_df["date"].dt.strftime("%Y-%m-%d")

    seasonal = df[df["city_id"] == city_id].groupby("season", as_index=False).agg(
        mean_demand=("water_demand_mld", "mean"),
        mean_supply=("water_supply_mld", "mean"),
        mean_gap=("supply_demand_gap_mld", "mean"),
        mean_stress=("water_stress_ratio", "mean"),
    ).round(2)

    return jsonify({
        "city_id": city_id,
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real ERA5 weather & city population)",
        "daily_series": c_df[["date_str", "water_demand_mld", "water_supply_mld", "supply_demand_gap_mld", "temperature_max_c", "rainfall_mm", "water_stress_ratio"]].rename(columns={"date_str": "date"}).to_dict(orient="records"),
        "seasonal_summary": seasonal.to_dict(orient="records"),
    })


@api_domains_bp.route("/water/predict", methods=["POST"])
def water_predict():
    body = request.get_json(force=True) or {}
    return jsonify(predict_water_demand(
        city_id=body.get("city_id", DEFAULT_CITY_ID),
        month=int(body.get("month", 4)),
        season=body.get("season", "Summer"),
        temp_mean_c=float(body.get("temp_mean_c", 30.0)),
        temp_max_c=float(body.get("temp_max_c", 36.0)),
        humidity_pct=float(body.get("humidity_pct", 45.0)),
        rainfall_mm=float(body.get("rainfall_mm", 0.0)),
        population_multiplier=1.0 + float(body.get("pop_growth_pct", 0.0)) / 100.0,
    ))


@api_domains_bp.route("/energy/analytics")
def energy_analytics():
    city_id = _city_arg()
    df = pd.read_parquet(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet")
    c_df = _filter_dates(df[df["city_id"] == city_id]).tail(240)
    c_df["date_str"] = c_df["date"].dt.strftime("%Y-%m-%d")

    seasonal = df[df["city_id"] == city_id].groupby("season", as_index=False).agg(
        mean_mw=("electricity_demand_mw", "mean"),
        max_mw=("electricity_demand_mw", "max"),
        mean_cdd=("cooling_degree_days", "mean"),
    ).round(2)

    return jsonify({
        "city_id": city_id,
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real ERA5 weather & city population)",
        "daily_series": c_df[["date_str", "electricity_demand_mw", "electricity_consumption_mwh", "temperature_max_c", "cooling_degree_days"]].rename(columns={"date_str": "date"}).to_dict(orient="records"),
        "seasonal_summary": seasonal.to_dict(orient="records"),
    })


@api_domains_bp.route("/energy/predict", methods=["POST"])
def energy_predict():
    body = request.get_json(force=True) or {}
    return jsonify(predict_electricity_demand(
        city_id=body.get("city_id", DEFAULT_CITY_ID),
        month=int(body.get("month", 5)),
        season=body.get("season", "Summer"),
        is_weekend=int(body.get("is_weekend", 0)),
        temp_mean_c=float(body.get("temp_mean_c", 31.0)),
        temp_max_c=float(body.get("temp_max_c", 37.0)),
        humidity_pct=float(body.get("humidity_pct", 48.0)),
        rainfall_mm=float(body.get("rainfall_mm", 0.0)),
        population_multiplier=1.0 + float(body.get("pop_growth_pct", 0.0)) / 100.0,
    ))


@api_domains_bp.route("/growth/analytics")
def growth_analytics():
    city_id = _city_arg()
    df = pd.read_parquet(PROCESSED_DATA_DIR / "city_urban_growth.parquet")
    c_df = df[df["city_id"] == city_id].sort_values("year").copy()
    # Fill trailing macro NaNs and convert any remaining NaNs to None for strict browser JSON
    for col in ["india_urban_pct", "india_gdp_per_capita_usd", "india_elec_kwh_per_capita", "india_mean_pm25"]:
        if col in c_df.columns:
            c_df[col] = c_df[col].ffill().bfill()
    c_df = c_df.round(2).replace({np.nan: None})
    all_2025 = df[df["year"] == 2025][["city_id", "city_name", "population", "built_up_area_km2", "population_density_per_km2"]].round(2).replace({np.nan: None})

    # Add ML-projected 2030 & 2035 city-level estimates from trained population/built-up models
    from src.prediction.predictor import predict_urban_growth
    projections = [predict_urban_growth(city_id, yr) for yr in [2026, 2030, 2035]]

    return jsonify({
        "city_id": city_id,
        "provenance": "REAL_REFERENCE_SERIES (Census of India + UN WUP + World Bank API)",
        "geo_resolution": "City / Urban Agglomeration level ONLY (never extrapolated to wards)",
        "series": c_df.to_dict(orient="records"),
        "city_comparison_2025": all_2025.to_dict(orient="records"),
        "ml_projections": projections,
    })


@api_domains_bp.route("/accessibility/analytics")
def accessibility_analytics():
    city_id = _city_arg()
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    pois_df = pd.read_parquet(PROCESSED_DATA_DIR / "osm_pois.parquet") if (PROCESSED_DATA_DIR / "osm_pois.parquet").exists() else pd.DataFrame()

    c_acc = acc_df[acc_df["city_id"] == city_id]
    c_pois = pois_df[pois_df["city_id"] == city_id] if not pois_df.empty else pd.DataFrame()
    poi_counts = c_pois["category"].value_counts().to_dict() if not c_pois.empty else {}

    return jsonify({
        "city_id": city_id,
        "provenance": "REAL_API (OpenStreetMap Overpass POIs)",
        "zones": c_acc.to_dict(orient="records"),
        "poi_counts": poi_counts,
        "total_pois": int(len(c_pois)),
    })
