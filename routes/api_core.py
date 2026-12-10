"""Core API routes: City Brain, 7-day forecasts, Digital Twin spatial layers, Data Dictionary, and PDF Reports."""

import json
from flask import Blueprint, jsonify, request, send_file
import pandas as pd

from config import CITIES, DEFAULT_CITY_ID, DEMO_DATA_DIR, EXTERNAL_DATA_DIR, PROCESSED_DATA_DIR
from src.data_ingestion.data_dictionary import get_data_dictionary
from src.data_ingestion.weather_air_quality import fetch_realtime_city_telemetry
from src.prediction.predictor import forecast_7_days
from src.reports.storyteller import export_city_pdf_report, generate_city_story
from src.simulation.city_brain import compute_city_brain_scores

api_core_bp = Blueprint("api_core", __name__, url_prefix="/api")


def _get_city_id() -> str:
    cid = request.args.get("city", DEFAULT_CITY_ID)
    return cid if cid in CITIES else DEFAULT_CITY_ID


@api_core_bp.route("/health")
def health():
    return jsonify({"status": "ok", "cities": list(CITIES.keys())})


@api_core_bp.route("/cities")
def list_cities():
    return jsonify({"cities": CITIES})


@api_core_bp.route("/city-brain")
def city_brain():
    city_id = _get_city_id()
    weights = {}
    for k in ["environment", "mobility", "infrastructure", "water_energy", "safety", "sustainability"]:
        if k in request.args:
            try:
                weights[k] = float(request.args[k])
            except ValueError:
                pass
    return jsonify(compute_city_brain_scores(city_id, weights or None))


@api_core_bp.route("/realtime")
def realtime_telemetry():
    city_id = _get_city_id()
    return jsonify(fetch_realtime_city_telemetry(city_id))


@api_core_bp.route("/forecast-7d")
def forecast_7d():
    city_id = _get_city_id()
    return jsonify(forecast_7_days(city_id))


@api_core_bp.route("/digital-twin")
def digital_twin_layers():
    city_id = _get_city_id()
    city = CITIES[city_id]

    aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    tr_df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    pois_df = pd.read_parquet(PROCESSED_DATA_DIR / "osm_pois.parquet") if (PROCESSED_DATA_DIR / "osm_pois.parquet").exists() else pd.DataFrame()
    ac_df = pd.read_parquet(DEMO_DATA_DIR / "road_accidents_demo.parquet")

    # Zone aggregate layers
    c_aq = aq_df[aq_df["city_id"] == city_id].groupby("zone_id", as_index=False).agg(
        mean_aqi=("indian_aqi", "mean"),
        mean_pm25=("pm2_5", "mean"),
        latest_aqi=("indian_aqi", "last"),
    )
    c_tr = tr_df[(tr_df["city_id"] == city_id) & (tr_df["hour"].isin([9, 18]))].groupby("zone_id", as_index=False).agg(
        peak_vc=("vc_ratio", "mean"),
        peak_vol=("traffic_volume", "mean"),
    )
    c_acc = acc_df[acc_df["city_id"] == city_id]
    zones_merged = c_acc.merge(c_aq, on="zone_id", how="left").merge(c_tr, on="zone_id", how="left")

    # Include all verified city POIs and top 250 high-risk segments for crisp map coverage
    c_pois = pois_df[pois_df["city_id"] == city_id] if not pois_df.empty else pd.DataFrame()
    if len(c_pois) > 400:
        c_pois = c_pois.sample(400, random_state=42)

    c_ac = ac_df[(ac_df["city_id"] == city_id) & (ac_df["accident_risk_class"] == "High")].head(250)

    # Optional municipal ward GeoJSON if downloaded
    ward_geojson = None
    ward_path = EXTERNAL_DATA_DIR / f"{city_id}_wards.geojson"
    if ward_path.exists():
        try:
            with open(ward_path, "r", encoding="utf-8") as f:
                ward_geojson = json.load(f)
        except Exception:
            ward_geojson = None

    return jsonify({
        "city": city,
        "zones": zones_merged.round(3).to_dict(orient="records"),
        "pois": c_pois[["category", "name", "sub_type", "lat", "lon"]].to_dict(orient="records") if not c_pois.empty else [],
        "high_risk_segments": c_ac[["road_name", "road_type", "lighting_condition", "weather_condition", "accident_risk_score", "historical_accident_count", "lat", "lon"]].to_dict(orient="records"),
        "has_ward_geojson": ward_geojson is not None,
        "ward_geojson": ward_geojson,
        "twin_disclaimer": "Interactive 2D/2.5D geospatial digital representation combining real OSM POIs, gridded CAMS AQI (~11 km), and calibrated corridor telemetry.",
    })


@api_core_bp.route("/data-dictionary")
def data_dictionary():
    manifest_path = PROCESSED_DATA_DIR / "ingestion_manifest.json"
    manifest = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    return jsonify({"data_dictionary": get_data_dictionary(), "manifest": manifest})


@api_core_bp.route("/story")
def city_story():
    city_id = _get_city_id()
    return jsonify(generate_city_story(city_id))


@api_core_bp.route("/report/pdf")
def download_pdf_report():
    city_id = _get_city_id()
    pdf_path = export_city_pdf_report(city_id)
    return send_file(pdf_path, as_attachment=True, download_name=pdf_path.name, mimetype="application/pdf")
