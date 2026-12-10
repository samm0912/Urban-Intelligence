"""Intelligence APIs: Area Recommendations, Risk Radar, Anomalies, Simulator, Comparison, AI Assistant, Model Registry."""

import json
from flask import Blueprint, jsonify, request

from config import ARTIFACTS_DIR, CITIES, DEFAULT_CITY_ID
from src.assistant.urban_assistant import answer_urban_query
from src.recommendations.engine import (
    OBJECTIVE_PROFILES,
    generate_risk_radar_and_recommendations,
    get_city_anomalies,
    recommend_urban_areas,
)
from src.simulation.city_brain import compare_cities, simulate_future_city

api_intel_bp = Blueprint("api_intel", __name__, url_prefix="/api")


def _city_arg() -> str:
    cid = request.args.get("city", DEFAULT_CITY_ID)
    return cid if cid in CITIES else DEFAULT_CITY_ID


@api_intel_bp.route("/recommendations/areas")
def area_recommendations():
    city_id = _city_arg()
    objective = request.args.get("objective", "new_hospital")
    return jsonify({
        "profiles": {k: v["label"] for k, v in OBJECTIVE_PROFILES.items()},
        "result": recommend_urban_areas(city_id, objective=objective),
    })


@api_intel_bp.route("/risk-radar")
def risk_radar():
    city_id = _city_arg()
    return jsonify(generate_risk_radar_and_recommendations(city_id))


@api_intel_bp.route("/anomalies")
def anomalies():
    city_id = _city_arg()
    return jsonify(get_city_anomalies(city_id))


@api_intel_bp.route("/simulate", methods=["POST"])
def simulate():
    body = request.get_json(force=True) or {}
    city_id = body.get("city_id", DEFAULT_CITY_ID)
    if city_id not in CITIES:
        city_id = DEFAULT_CITY_ID
    return jsonify(simulate_future_city(
        city_id=city_id,
        pop_growth_pct=float(body.get("pop_growth_pct", 0.0)),
        traffic_demand_pct=float(body.get("traffic_demand_pct", 0.0)),
        vehicle_growth_pct=float(body.get("vehicle_growth_pct", 0.0)),
        green_cover_pct=float(body.get("green_cover_pct", 0.0)),
        water_efficiency_pct=float(body.get("water_efficiency_pct", 0.0)),
        elec_demand_pct=float(body.get("elec_demand_pct", 0.0)),
        public_transport_pct=float(body.get("public_transport_pct", 0.0)),
    ))


@api_intel_bp.route("/compare")
def compare():
    raw_cities = request.args.get("cities", "bengaluru,delhi")
    city_ids = [c.strip() for c in raw_cities.split(",") if c.strip() in CITIES]
    return jsonify(compare_cities(city_ids))


@api_intel_bp.route("/assistant", methods=["POST"])
def assistant():
    body = request.get_json(force=True) or {}
    query = body.get("query", "")
    city_id = body.get("city_id", DEFAULT_CITY_ID)
    if city_id not in CITIES:
        city_id = DEFAULT_CITY_ID
    return jsonify(answer_urban_query(query, city_id=city_id))


@api_intel_bp.route("/models/registry")
def model_registry():
    reg_path = ARTIFACTS_DIR / "model_registry.json"
    if not reg_path.exists():
        return jsonify({"error": "Model registry not generated yet."}), 404
    with open(reg_path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))
