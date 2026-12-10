"""Comprehensive pytest suite covering data validation, ML inference, City Brain, simulation, assistant & Flask APIs."""

import json
from pathlib import Path
import pytest
import pandas as pd

from app import create_app
from config import ARTIFACTS_DIR, CITIES, DEMO_DATA_DIR, PROCESSED_DATA_DIR
from src.assistant.urban_assistant import answer_urban_query
from src.prediction.predictor import (
    forecast_7_days,
    predict_accident_risk,
    predict_air_quality,
    predict_electricity_demand,
    predict_traffic,
    predict_water_demand,
)
from src.recommendations.engine import recommend_urban_areas
from src.simulation.city_brain import compare_cities, compute_city_brain_scores, simulate_future_city


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_processed_and_demo_datasets_exist_and_valid():
    aq = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    wx = pd.read_parquet(PROCESSED_DATA_DIR / "weather_daily.parquet")
    acc = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    gr = pd.read_parquet(PROCESSED_DATA_DIR / "city_urban_growth.parquet")
    tr = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")

    assert len(aq) > 5000
    assert aq["city_id"].nunique() == len(CITIES)
    assert len(wx) > 3000
    assert len(acc) == sum(len(c["zones"]) for c in CITIES.values())
    assert "accessibility_cluster" in acc.columns
    assert len(gr) > 100
    assert len(tr) > 10000
    assert (tr["provenance"] == "CALIBRATED_BENCHMARK_DEMO").all()


def test_model_registry_metrics_populated():
    reg_path = ARTIFACTS_DIR / "model_registry.json"
    assert reg_path.exists()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    for mod in ["air_quality", "traffic", "road_safety", "water", "energy", "urban_growth", "accessibility_clustering"]:
        assert mod in reg["modules"]


def test_ml_inference_engines():
    aq = predict_air_quality("bengaluru", "blr_central", 45.0, 80.0, 28.0, 26.0, 62.0, 0.0, 10.0)
    assert aq["predicted_pm25"] > 0
    assert aq["predicted_indian_aqi"] > 0

    tr = predict_traffic("bengaluru", "blr_east", 18, 2, 0, 27.0, 0.0)
    assert tr["predicted_traffic_volume"] > 0
    assert tr["predicted_congestion"] in {"Low", "Moderate", "High", "Severe"}

    sf = predict_accident_risk("delhi", "primary", 4, 50, 6.0, "Dark - Unlit", "Rainy", 22)
    assert sf["predicted_risk_class"] in {"Low", "Moderate", "High"}

    wt = predict_water_demand("pune", 4, "Summer", 31.0, 38.0, 40.0, 0.0)
    assert wt["predicted_water_demand_mld"] > 100

    en = predict_electricity_demand("mumbai", 5, "Summer", 0, 32.0, 36.0, 72.0, 0.0)
    assert en["predicted_electricity_mw"] > 200


def test_city_brain_simulator_comparison_and_assistant():
    brain = compute_city_brain_scores("bengaluru")
    assert 0 <= brain["indices"]["overall_city_intelligence_score"] <= 100

    sim = simulate_future_city("bengaluru", pop_growth_pct=20, green_cover_pct=15)
    assert sim["outcomes"]["water_demand_mld"]["scenario"] > sim["outcomes"]["water_demand_mld"]["baseline"]

    cmp_res = compare_cities(["bengaluru", "delhi"])
    assert len(cmp_res["cities"]) == 2

    rec = recommend_urban_areas("bengaluru", objective="new_hospital")
    assert len(rec["ranked_zones"]) == len(CITIES["bengaluru"]["zones"])
    assert rec["ranked_zones"][0]["rank"] == 1

    ans = answer_urban_query("Which area has the highest recorded pollution?", city_id="delhi")
    assert len(ans["answer"]) > 30


@pytest.mark.parametrize("route", [
    "/", "/digital-twin", "/traffic", "/environment", "/safety",
    "/water", "/energy", "/growth", "/accessibility", "/recommendations",
    "/simulation", "/comparison", "/assistant", "/models", "/reports",
])
def test_all_html_routes_return_200(client, route):
    resp = client.get(f"{route}?city=bengaluru")
    assert resp.status_code == 200


def test_api_endpoints_and_pdf_export(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/realtime?city=bengaluru").status_code == 200
    assert client.get("/api/city-brain?city=bengaluru").status_code == 200
    assert client.get("/api/traffic/analytics?city=bengaluru").status_code == 200
    assert client.get("/api/environment/analytics?city=delhi").status_code == 200
    assert client.get("/api/safety/analytics?city=mumbai").status_code == 200
    assert client.get("/api/water/analytics?city=pune").status_code == 200
    assert client.get("/api/energy/analytics?city=hyderabad").status_code == 200
    growth_resp = client.get("/api/growth/analytics?city=chennai")
    assert growth_resp.status_code == 200
    assert "NaN" not in growth_resp.get_data(as_text=True)
    assert len(growth_resp.get_json()["ml_projections"]) == 3
    assert client.get("/api/accessibility/analytics?city=bengaluru").status_code == 200
    assert client.get("/api/digital-twin?city=bengaluru").status_code == 200
    assert client.get("/api/digital-twin?city=bengaluru&include_wards=0").status_code == 200
    assert client.get("/api/digital-twin/wards?city=bengaluru").status_code == 200
    assert client.get("/api/models/registry").status_code == 200
    assert client.get("/api/data-dictionary").status_code == 200

    for ep in [
        "/api/city-brain?city=bengaluru",
        "/api/traffic/analytics?city=bengaluru",
        "/api/environment/analytics?city=bengaluru",
        "/api/safety/analytics?city=bengaluru",
        "/api/water/analytics?city=bengaluru",
        "/api/energy/analytics?city=bengaluru",
        "/api/growth/analytics?city=bengaluru",
        "/api/accessibility/analytics?city=bengaluru",
    ]:
        r = client.get(ep)
        assert r.status_code == 200
        assert "NaN" not in r.get_data(as_text=True)

    home_html = client.get("/?city=bengaluru").get_data(as_text=True)
    assert "themeToggleBtn" in home_html
    assert "navProgress" in home_html

    pdf_resp = client.get("/api/report/pdf?city=bengaluru")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert len(pdf_resp.data) > 1000


def test_vercel_entrypoint_import():
    from api.index import app as vercel_app
    with vercel_app.test_client() as vc:
        resp = vc.get("/api/health")
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "ok"
