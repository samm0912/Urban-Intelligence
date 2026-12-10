"""City Brain Intelligence Engine, Future City Simulator & City Comparison Lab."""

from typing import Any
import numpy as np
import pandas as pd

from config import CITIES, DEMO_DATA_DIR, PROCESSED_DATA_DIR
from src.prediction.predictor import (
    get_city_baseline_context,
    predict_electricity_demand,
    predict_traffic,
    predict_water_demand,
)


DEFAULT_WEIGHTS = {
    "environment": 0.25,
    "mobility": 0.20,
    "infrastructure": 0.20,
    "water_energy": 0.15,
    "safety": 0.10,
    "sustainability": 0.10,
}


def compute_city_brain_scores(city_id: str, weights: dict[str, float] | None = None) -> dict[str, Any]:
    """
    Compute normalized, transparent 0-100 City Brain indices and Overall City Intelligence Score.
    Never combines raw units without explicit min-max normalization and documented weights.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    w_sum = sum(max(0.0, float(v)) for v in w.values()) or 1.0
    w = {k: round(max(0.0, float(v)) / w_sum, 4) for k, v in w.items()}

    aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    tr_df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    wt_df = pd.read_parquet(DEMO_DATA_DIR / "water_demand_daily_demo.parquet")
    en_df = pd.read_parquet(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet")
    ac_df = pd.read_parquet(DEMO_DATA_DIR / "road_accidents_demo.parquet")

    c_aq = aq_df[aq_df["city_id"] == city_id].tail(180)
    c_acc = acc_df[acc_df["city_id"] == city_id]
    c_tr = tr_df[tr_df["city_id"] == city_id].tail(600)
    c_wt = wt_df[wt_df["city_id"] == city_id].tail(90)
    c_en = en_df[en_df["city_id"] == city_id].tail(90)
    c_ac = ac_df[ac_df["city_id"] == city_id]

    # 1. Environmental Health Index (0-100): 70% AQI cleanliness + 30% park accessibility
    mean_aqi = float(c_aq["indian_aqi"].mean()) if not c_aq.empty else 120.0
    mean_pm25 = float(c_aq["pm2_5"].mean()) if not c_aq.empty else 45.0
    aqi_score = max(0.0, min(100.0, 100.0 * (1.0 - (mean_aqi - 25.0) / 325.0)))
    park_score = float(c_acc["park_access_score"].mean()) if not c_acc.empty else 50.0
    env_index = round(0.70 * aqi_score + 0.30 * park_score, 1)

    # 2. Mobility Index (0-100): 55% inverse peak V/C congestion + 45% OSM transit accessibility
    peak_tr = c_tr[c_tr["hour"].isin([9, 18])]
    mean_vc = float(peak_tr["vc_ratio"].mean()) if not peak_tr.empty else 0.85
    vc_score = max(0.0, min(100.0, 100.0 * (1.0 - max(0.0, mean_vc - 0.35) / 0.90)))
    transit_score = float(c_acc["transit_access_score"].mean()) if not c_acc.empty else 55.0
    mobility_index = round(0.55 * vc_score + 0.45 * transit_score, 1)

    # 3. Infrastructure Index (0-100): OSM hospital, school, market & emergency accessibility
    if not c_acc.empty:
        infra_index = round(float(
            0.30 * c_acc["hospital_access_score"].mean()
            + 0.25 * c_acc["school_access_score"].mean()
            + 0.25 * c_acc["emergency_access_score"].mean()
            + 0.20 * c_acc["market_access_score"].mean()
        ), 1)
    else:
        infra_index = 55.0

    # 4. Water & Energy Resource Index (0-100)
    mean_water_stress = float(c_wt["water_stress_ratio"].mean()) if not c_wt.empty else 0.95
    water_margin_score = max(0.0, min(100.0, 100.0 * (1.25 - mean_water_stress) / 0.50))
    # Energy stability: inverse of peak-to-mean ratio variance
    en_cv = float(c_en["electricity_demand_mw"].std() / max(c_en["electricity_demand_mw"].mean(), 1.0)) if not c_en.empty else 0.12
    energy_stability_score = max(0.0, min(100.0, 100.0 * (1.0 - min(en_cv, 0.35) / 0.35)))
    resource_index = round(0.55 * water_margin_score + 0.45 * energy_stability_score, 1)

    # 5. Road Safety Index (0-100): inverse of High-risk road segment proportion
    high_risk_share = float((c_ac["accident_risk_class"] == "High").mean()) if not c_ac.empty else 0.25
    safety_index = round(max(0.0, min(100.0, 100.0 * (1.0 - high_risk_share * 1.4))), 1)

    # 6. Sustainability Index (0-100)
    sustainability_index = round(
        0.35 * env_index + 0.25 * park_score + 0.20 * transit_score + 0.20 * water_margin_score,
        1,
    )

    # 7. Urban Health Index (composite of Environment, Infrastructure & Safety)
    urban_health_index = round(0.40 * env_index + 0.35 * infra_index + 0.25 * safety_index, 1)

    overall_score = round(
        w["environment"] * env_index
        + w["mobility"] * mobility_index
        + w["infrastructure"] * infra_index
        + w["water_energy"] * resource_index
        + w["safety"] * safety_index
        + w["sustainability"] * sustainability_index,
        1,
    )

    return {
        "city_id": city_id,
        "city_name": CITIES[city_id]["name"],
        "weights": w,
        "indices": {
            "overall_city_intelligence_score": overall_score,
            "urban_health_index": urban_health_index,
            "environmental_health_index": env_index,
            "mobility_index": mobility_index,
            "infrastructure_index": infra_index,
            "resource_resilience_index": resource_index,
            "road_safety_index": safety_index,
            "sustainability_index": sustainability_index,
        },
        "raw_metrics": {
            "mean_recent_indian_aqi": round(mean_aqi, 1),
            "mean_recent_pm25": round(mean_pm25, 1),
            "mean_peak_vc_ratio": round(mean_vc, 3),
            "mean_water_stress_ratio": round(mean_water_stress, 3),
            "high_risk_road_share_pct": round(high_risk_share * 100.0, 1),
            "mean_osm_accessibility": round(float(c_acc["overall_accessibility_score"].mean()) if not c_acc.empty else 55.0, 1),
        },
        "formula_notes": {
            "environmental_health_index": "0.70 * normalized_inverse_CPCB_AQI + 0.30 * OSM_park_access_score",
            "mobility_index": "0.55 * normalized_inverse_peak_VC_ratio + 0.45 * OSM_transit_access_score",
            "infrastructure_index": "0.30 * hospital + 0.25 * school + 0.25 * emergency + 0.20 * market (OSM scores)",
            "resource_resilience_index": "0.55 * water_supply_headroom + 0.45 * electricity_load_stability",
            "sustainability_index": "0.35 * env_health + 0.25 * park_access + 0.20 * transit_access + 0.20 * water_headroom",
        },
    }


def simulate_future_city(
    city_id: str,
    pop_growth_pct: float = 0.0,
    traffic_demand_pct: float = 0.0,
    vehicle_growth_pct: float = 0.0,
    green_cover_pct: float = 0.0,
    water_efficiency_pct: float = 0.0,
    elec_demand_pct: float = 0.0,
    public_transport_pct: float = 0.0,
) -> dict[str, Any]:
    """
    What-if Simulation Laboratory: runs trained ML models on baseline vs modified scenario inputs.
    Clearly separates direct ML feature perturbations from transparent documented policy elasticities.
    """
    ctx = get_city_baseline_context(city_id)
    lwx = ctx["latest_wx"]
    laq = ctx["latest_aq"]

    t_mean = float(lwx.get("temperature_2m_mean", 27.0))
    t_max = float(lwx.get("temperature_2m_max", 32.0))
    hum = float(lwx.get("relative_humidity_2m_mean", 60.0))
    rain = float(lwx.get("precipitation_sum", 1.0))
    month = 4  # Representative warm pre-monsoon stress month
    season = "Summer"

    # Baseline predictions from trained ML models
    base_water = predict_water_demand(city_id, month, season, t_mean, t_max, hum, rain, population_multiplier=1.0)
    base_elec = predict_electricity_demand(city_id, month, season, 0, t_mean, t_max, hum, rain, population_multiplier=1.0)
    base_traffic = predict_traffic(city_id, ctx["zone_id"], 18, 2, 0, t_mean, rain)
    base_aqi = float(laq.get("indian_aqi", 110.0))
    base_pm25 = float(laq.get("pm2_5", 42.0))

    # Scenario inputs feeding trained ML models:
    pop_mult = max(0.5, 1.0 + pop_growth_pct / 100.0)
    # Urban heat island mitigation from green cover: ~0.04 degC cooling per +1% urban green cover
    t_mean_mod = t_mean - 0.04 * green_cover_pct
    t_max_mod = t_max - 0.05 * green_cover_pct

    # Water ML model run with modified population & temperature, then water efficiency policy factor
    sim_water_raw = predict_water_demand(city_id, month, season, t_mean_mod, t_max_mod, hum, rain, population_multiplier=pop_mult)
    water_eff_factor = max(0.65, 1.0 - 0.65 * (water_efficiency_pct / 100.0))
    sim_water_mld = round(sim_water_raw["predicted_water_demand_mld"] * water_eff_factor, 1)

    # Electricity ML model run with modified population & UHI-adjusted temperature, plus demand shift
    sim_elec_raw = predict_electricity_demand(city_id, month, season, 0, t_mean_mod, t_max_mod, hum, rain, population_multiplier=pop_mult)
    elec_shift_factor = max(0.60, 1.0 + (elec_demand_pct / 100.0) * 0.85)
    sim_elec_mw = round(sim_elec_raw["predicted_electricity_mw"] * elec_shift_factor, 1)

    # Traffic simulation: combine population pressure, vehicle growth, traffic demand & modal shift to public transport
    # Public transport shift removes private passenger car-equivalent volume at ~0.42 elasticity
    modal_relief = 1.0 - 0.42 * (public_transport_pct / 100.0)
    traffic_pressure = (1.0 + 0.55 * (pop_growth_pct / 100.0) + 0.65 * (traffic_demand_pct / 100.0) + 0.50 * (vehicle_growth_pct / 100.0)) * modal_relief
    sim_traffic_vol = round(max(120.0, base_traffic["predicted_traffic_volume"] * traffic_pressure), 1)
    sim_vc = round(sim_traffic_vol / max(base_traffic["road_capacity"], 1.0), 3)

    # Air quality impact: traffic emissions (~35% share of urban PM2.5) & green canopy deposition (~0.35% PM2.5 removal per +1% green cover)
    traffic_delta_ratio = (sim_traffic_vol / max(base_traffic["predicted_traffic_volume"], 1.0)) - 1.0
    green_dep_factor = max(0.75, 1.0 - 0.0035 * green_cover_pct)
    sim_pm25 = round(max(5.0, base_pm25 * (1.0 + 0.35 * traffic_delta_ratio) * green_dep_factor), 2)
    sim_aqi = round(max(10.0, base_aqi * (sim_pm25 / max(base_pm25, 1.0))), 1)

    def _delta(base_v, sim_v, unit):
        diff = round(sim_v - base_v, 2)
        pct = round(100.0 * diff / max(abs(base_v), 1e-6), 2)
        return {"baseline": round(base_v, 2), "scenario": round(sim_v, 2), "difference": diff, "pct_change": pct, "unit": unit}

    return {
        "city_id": city_id,
        "city_name": CITIES[city_id]["name"],
        "inputs": {
            "pop_growth_pct": pop_growth_pct,
            "traffic_demand_pct": traffic_demand_pct,
            "vehicle_growth_pct": vehicle_growth_pct,
            "green_cover_pct": green_cover_pct,
            "water_efficiency_pct": water_efficiency_pct,
            "elec_demand_pct": elec_demand_pct,
            "public_transport_pct": public_transport_pct,
        },
        "outcomes": {
            "water_demand_mld": _delta(base_water["predicted_water_demand_mld"], sim_water_mld, "MLD"),
            "electricity_demand_mw": _delta(base_elec["predicted_electricity_mw"], sim_elec_mw, "MW"),
            "peak_traffic_volume": _delta(base_traffic["predicted_traffic_volume"], sim_traffic_vol, "veh/hr"),
            "peak_vc_ratio": _delta(base_traffic["vc_ratio"], sim_vc, "V/C ratio"),
            "pm25_ug_m3": _delta(base_pm25, sim_pm25, "ug/m3"),
            "indian_aqi": _delta(base_aqi, sim_aqi, "CPCB AQI"),
        },
        "modeling_methodology": (
            "Water & Electricity baselines/scenarios invoke the trained XGBoost/RF regressors directly with perturbed population and "
            "UHI-adjusted temperature inputs. Traffic modal-shift, green-canopy PM2.5 deposition, and water conservation apply documented "
            "elasticity coefficients and should be interpreted as scenario planning estimates rather than physical measurements."
        ),
    }


def compare_cities(city_ids: list[str]) -> dict[str, Any]:
    """Compare 2+ cities strictly on compatible definitions, units, dates, and geographic resolutions."""
    valid_ids = [cid for cid in city_ids if cid in CITIES]
    if len(valid_ids) < 2:
        valid_ids = ["bengaluru", "delhi"]

    aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    gr_df = pd.read_parquet(PROCESSED_DATA_DIR / "city_urban_growth.parquet")
    tr_df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    wt_df = pd.read_parquet(DEMO_DATA_DIR / "water_demand_daily_demo.parquet")
    en_df = pd.read_parquet(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet")

    comparison = []
    for cid in valid_ids:
        brain = compute_city_brain_scores(cid)
        c_aq = aq_df[aq_df["city_id"] == cid]
        c_acc = acc_df[acc_df["city_id"] == cid]
        c_gr = gr_df[gr_df["city_id"] == cid].sort_values("year")
        c_tr = tr_df[(tr_df["city_id"] == cid) & (tr_df["hour"].isin([9, 18]))]
        c_wt = wt_df[wt_df["city_id"] == cid]
        c_en = en_df[en_df["city_id"] == cid]

        pop_2011 = float(c_gr[c_gr["year"] == 2011]["population"].iloc[0]) if not c_gr[c_gr["year"] == 2011].empty else 1.0
        pop_2025 = float(c_gr[c_gr["year"] == 2025]["population"].iloc[0]) if not c_gr[c_gr["year"] == 2025].empty else pop_2011
        growth_pct = round(100.0 * (pop_2025 - pop_2011) / max(pop_2011, 1.0), 1)

        comparison.append({
            "city_id": cid,
            "city_name": CITIES[cid]["name"],
            "state": CITIES[cid]["state"],
            "brain_indices": brain["indices"],
            "indicators": {
                "mean_pm25_ug_m3": round(float(c_aq["pm2_5"].mean()), 1),
                "mean_indian_aqi": round(float(c_aq["indian_aqi"].mean()), 1),
                "population_2025_millions": round(pop_2025 / 1_000_000, 2),
                "pop_growth_2011_2025_pct": growth_pct,
                "hospital_access_score": round(float(c_acc["hospital_access_score"].mean()), 1),
                "park_access_score": round(float(c_acc["park_access_score"].mean()), 1),
                "transit_access_score": round(float(c_acc["transit_access_score"].mean()), 1),
                "mean_peak_traffic_vol": round(float(c_tr["traffic_volume"].mean()), 1),
                "mean_water_demand_mld": round(float(c_wt["water_demand_mld"].mean()), 1),
                "mean_electricity_mw": round(float(c_en["electricity_demand_mw"].mean()), 1),
            },
        })

    return {
        "cities": comparison,
        "compatibility_metadata": {
            "air_quality": "Compatible: Open-Meteo CAMS 2024-2025 daily mean, ug/m3 & CPCB AQI, ~11 km grid",
            "accessibility": "Compatible: OpenStreetMap Overpass POIs within 12 km city radius, 0-100 index",
            "population": "Compatible: Census/UN WUP urban agglomeration totals (2011-2025)",
            "traffic_water_energy": "Compatible: Calibrated Benchmark Demo (2023-2025 daily/hourly, MLD, MW, veh/hr)",
        },
    }
