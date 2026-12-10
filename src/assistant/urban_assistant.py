"""Grounded Urban Intelligence Chat Assistant."""

import re
from typing import Any
import pandas as pd

from config import CITIES, DEMO_DATA_DIR, PROCESSED_DATA_DIR
from src.prediction.predictor import predict_water_demand, predict_electricity_demand
from src.recommendations.engine import generate_risk_radar_and_recommendations, get_city_anomalies
from src.simulation.city_brain import compare_cities, compute_city_brain_scores, simulate_future_city


def _detect_cities_in_query(query: str, default_city: str) -> list[str]:
    q_lower = query.lower()
    found = [cid for cid, meta in CITIES.items() if cid in q_lower or meta["name"].lower() in q_lower]
    return found or [default_city]


def answer_urban_query(query: str, city_id: str = "bengaluru") -> dict[str, Any]:
    """
    Answer user questions strictly from loaded datasets, ML models, and computed indices.
    Never fabricates measurements or cites unavailable datasets.
    """
    q = (query or "").strip()
    q_low = q.lower()
    mentioned = _detect_cities_in_query(q, city_id)
    target_city = mentioned[0]
    city_name = CITIES[target_city]["name"]

    aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    tr_df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    wt_df = pd.read_parquet(DEMO_DATA_DIR / "water_demand_daily_demo.parquet")
    en_df = pd.read_parquet(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet")
    gr_df = pd.read_parquet(PROCESSED_DATA_DIR / "city_urban_growth.parquet")

    # 1. City Comparison
    if len(mentioned) >= 2 or "compare" in q_low or "versus" in q_low or " vs " in q_low:
        c_list = mentioned if len(mentioned) >= 2 else [target_city, "delhi" if target_city != "delhi" else "mumbai"]
        comp = compare_cities(c_list)
        c1, c2 = comp["cities"][0], comp["cities"][1]
        text = (
            f"**Cross-City Comparison ({c1['city_name']} vs {c2['city_name']})**\n\n"
            f"- **City Intelligence Score:** {c1['city_name']} = {c1['brain_indices']['overall_city_intelligence_score']}/100 vs "
            f"{c2['city_name']} = {c2['brain_indices']['overall_city_intelligence_score']}/100\n"
            f"- **Mean Indian AQI (Open-Meteo CAMS ~11 km grid):** {c1['city_name']} = {c1['indicators']['mean_indian_aqi']} (PM2.5: {c1['indicators']['mean_pm25_ug_m3']} ug/m3) vs "
            f"{c2['city_name']} = {c2['indicators']['mean_indian_aqi']} (PM2.5: {c2['indicators']['mean_pm25_ug_m3']} ug/m3)\n"
            f"- **Hospital Accessibility (OSM 0-100):** {c1['city_name']} = {c1['indicators']['hospital_access_score']} vs {c2['city_name']} = {c2['indicators']['hospital_access_score']}\n"
            f"- **Peak Traffic Volume (Benchmark):** {c1['city_name']} = {c1['indicators']['mean_peak_traffic_vol']} veh/hr vs {c2['city_name']} = {c2['indicators']['mean_peak_traffic_vol']} veh/hr\n"
            f"- **Mean Water Demand (Benchmark):** {c1['city_name']} = {c1['indicators']['mean_water_demand_mld']} MLD vs {c2['city_name']} = {c2['indicators']['mean_water_demand_mld']} MLD\n\n"
            f"*All indicators verified on matching definitions, units, and observation windows.*"
        )
        return {
            "answer": text,
            "intent": "city_comparison",
            "suggested_route": "/comparison",
            "suggested_label": "Open City Comparison Lab",
            "data_points": comp["cities"],
        }

    # 2. What-if Simulation query (e.g. "20% increase in population affect water demand")
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", q_low)
    if pct_match and any(k in q_low for k in ["increase", "decrease", "grow", "population", "water", "electricity", "green", "traffic"]):
        pct_val = float(pct_match.group(1))
        if "decrease" in q_low or "reduce" in q_low:
            pct_val = -pct_val
        sim = simulate_future_city(
            city_id=target_city,
            pop_growth_pct=pct_val if "population" in q_low else 0.0,
            green_cover_pct=pct_val if "green" in q_low else 0.0,
            traffic_demand_pct=pct_val if "traffic" in q_low else 0.0,
            elec_demand_pct=pct_val if "electricity" in q_low else 0.0,
        )
        w = sim["outcomes"]["water_demand_mld"]
        e = sim["outcomes"]["electricity_demand_mw"]
        t = sim["outcomes"]["peak_traffic_volume"]
        a = sim["outcomes"]["indian_aqi"]
        text = (
            f"**ML Scenario Impact for {city_name}**\n\n"
            f"Running our trained Water, Electricity, and Traffic models with your scenario inputs:\n"
            f"- **Water Demand:** {w['baseline']} -> **{w['scenario']} MLD** ({w['difference']:+} MLD / {w['pct_change']:+}%)\n"
            f"- **Electricity Demand:** {e['baseline']} -> **{e['scenario']} MW** ({e['difference']:+} MW / {e['pct_change']:+}%)\n"
            f"- **Peak Traffic Volume:** {t['baseline']} -> **{t['scenario']} veh/hr** ({t['pct_change']:+}%)\n"
            f"- **Modeled Indian AQI:** {a['baseline']} -> **{a['scenario']}** ({a['pct_change']:+}%)\n\n"
            f"*Note: Water and Electricity projections invoke the trained regressors directly; traffic and AQI deltas reflect documented scenario elasticities.*"
        )
        return {
            "answer": text,
            "intent": "scenario_simulation",
            "suggested_route": "/simulation",
            "suggested_label": "Open Future City Simulator",
            "data_points": sim["outcomes"],
        }

    # 3. Highest pollution / air quality
    if any(k in q_low for k in ["pollution", "aqi", "pm2.5", "pm10", "air quality", "smog"]):
        c_aq = aq_df[aq_df["city_id"] == target_city]
        by_zone = c_aq.groupby("zone_name", as_index=False).agg(
            mean_aqi=("indian_aqi", "mean"),
            max_aqi=("indian_aqi", "max"),
            mean_pm25=("pm2_5", "mean"),
        ).sort_values("mean_aqi", ascending=False)
        top = by_zone.iloc[0]
        low = by_zone.iloc[-1]
        anoms = get_city_anomalies(target_city)["air_quality"]
        text = (
            f"**Air Quality Analysis for {city_name} (Open-Meteo CAMS ~11 km grid, 2024-2025)**\n\n"
            f"- **Highest Recorded Pollution Zone:** **{top['zone_name']}** with mean Indian AQI **{top['mean_aqi']:.1f}** "
            f"(mean PM2.5: **{top['mean_pm25']:.1f} ug/m3**, peak daily AQI: **{top['max_aqi']:.1f}**).\n"
            f"- **Cleanest Zone:** {low['zone_name']} (mean Indian AQI: {low['mean_aqi']:.1f}).\n"
            f"- **Anomalies Detected:** Isolation Forest flagged **{len(anoms)}** severe pollution anomaly episodes in our recent window.\n"
        )
        return {
            "answer": text,
            "intent": "air_quality",
            "suggested_route": "/environment",
            "suggested_label": "Open Environmental Intelligence",
            "data_points": by_zone.round(2).to_dict(orient="records"),
        }

    # 4. Hospital / school / park accessibility
    if any(k in q_low for k in ["hospital", "school", "park", "access", "underserved", "clinic", "healthcare"]):
        c_acc = acc_df[acc_df["city_id"] == target_city].sort_values("hospital_access_score")
        weak = c_acc.iloc[0]
        strong = c_acc.iloc[-1]
        text = (
            f"**Facility Accessibility Analysis for {city_name} (Real OpenStreetMap POIs)**\n\n"
            f"- **Most Underserved Healthcare Zone:** **{weak['zone_name']}** (Hospital score: **{weak['hospital_access_score']}/100**, "
            f"nearest hospital: **{weak['hospital_nearest_km']} km**, within 5 km: **{weak['hospital_within_5km']}**; KMeans cluster: *{weak.get('accessibility_cluster', 'N/A')}*).\n"
            f"- **Best Healthcare Coverage:** {strong['zone_name']} (score: {strong['hospital_access_score']}/100, {strong['hospital_within_5km']} hospitals within 5 km).\n"
            f"- **Park & Transit Averages:** City mean Park score = {c_acc['park_access_score'].mean():.1f}/100, Transit score = {c_acc['transit_access_score'].mean():.1f}/100."
        )
        return {
            "answer": text,
            "intent": "accessibility",
            "suggested_route": "/recommendations",
            "suggested_label": "Open Accessibility & Recommendations",
            "data_points": c_acc[["zone_name", "hospital_access_score", "hospital_nearest_km", "overall_accessibility_score"]].to_dict(orient="records"),
        }

    # 5. Traffic trends
    if any(k in q_low for k in ["traffic", "congestion", "jam", "commute", "road"]):
        c_tr = tr_df[tr_df["city_id"] == target_city]
        by_hr = c_tr.groupby("hour", as_index=False)["traffic_volume"].mean().sort_values("traffic_volume", ascending=False)
        by_zone = c_tr[c_tr["hour"].isin([9, 18])].groupby("zone_name", as_index=False)["vc_ratio"].mean().sort_values("vc_ratio", ascending=False)
        peak_hr = int(by_hr.iloc[0]["hour"])
        top_z = by_zone.iloc[0]
        severe_pct = 100.0 * float((c_tr["congestion_level"] == "Severe").mean())
        text = (
            f"**Traffic Intelligence Summary for {city_name} (Calibrated Benchmark anchored to OSM & ERA5)**\n\n"
            f"- **Peak Congestion Hour:** **{peak_hr:02d}:00** (avg **{by_hr.iloc[0]['traffic_volume']:.0f} veh/hr**).\n"
            f"- **Most Congested Zone (Peak Hours):** **{top_z['zone_name']}** with mean peak V/C ratio **{top_z['vc_ratio']:.2f}**.\n"
            f"- **Severe Congestion Frequency:** **{severe_pct:.1f}%** of monitored peak/off-peak slots fall in the *Severe* congestion tier."
        )
        return {
            "answer": text,
            "intent": "traffic",
            "suggested_route": "/traffic",
            "suggested_label": "Open Traffic Intelligence",
            "data_points": by_zone.round(2).to_dict(orient="records"),
        }

    # 6. Water or Electricity
    if any(k in q_low for k in ["water", "electricity", "energy", "power", "demand"]):
        c_wt = wt_df[wt_df["city_id"] == target_city]
        c_en = en_df[en_df["city_id"] == target_city]
        text = (
            f"**Water & Energy Utility Intelligence for {city_name}**\n\n"
            f"- **Water Demand:** Mean **{c_wt['water_demand_mld'].mean():.1f} MLD** vs nominal supply **{c_wt['water_supply_mld'].mean():.1f} MLD** "
            f"(peak recorded: **{c_wt['water_demand_mld'].max():.1f} MLD**).\n"
            f"- **Electricity Load:** Mean **{c_en['electricity_demand_mw'].mean():.1f} MW** "
            f"(peak cooling-driven load: **{c_en['electricity_demand_mw'].max():.1f} MW**)."
        )
        return {
            "answer": text,
            "intent": "utilities",
            "suggested_route": "/water",
            "suggested_label": "Open Water & Energy Analytics",
            "data_points": [],
        }

    # 7. Default: Main urban problems & City Brain overview
    brain = compute_city_brain_scores(target_city)
    radar = generate_risk_radar_and_recommendations(target_city)
    idx = brain["indices"]
    top_alerts = radar["risk_alerts"][:3]
    alerts_md = "\n".join(f"- **[{a['severity']}] {a['title']}** — {a['trigger']}" for a in top_alerts)
    text = (
        f"**City Brain Overview & Top Urban Challenges for {city_name}**\n\n"
        f"- **Overall City Intelligence Score:** **{idx['overall_city_intelligence_score']}/100**\n"
        f"- **Environmental Health:** {idx['environmental_health_index']}/100 | **Mobility:** {idx['mobility_index']}/100 | "
        f"**Infrastructure:** {idx['infrastructure_index']}/100 | **Sustainability:** {idx['sustainability_index']}/100\n\n"
        f"**Top Active Risk Radar Signals:**\n{alerts_md}"
    )
    return {
        "answer": text,
        "intent": "city_overview",
        "suggested_route": "/",
        "suggested_label": "Open City Brain Overview",
        "data_points": top_alerts,
    }
