"""Intelligent Urban Area Recommendation, Risk Radar, Smart Recommendations & Anomaly Aggregator."""

from typing import Any
import numpy as np
import pandas as pd

from config import CITIES, DEMO_DATA_DIR, PROCESSED_DATA_DIR


OBJECTIVE_PROFILES = {
    "new_hospital": {
        "label": "Best Area for a New Hospital",
        "description": "Prioritizes zones with lower existing hospital coverage, higher congestion/accident pressure, and moderate/high transit access.",
        "weights": {"hospital_gap": 0.45, "transit": 0.25, "emergency_need": 0.20, "air_risk_need": 0.10},
    },
    "new_school": {
        "label": "Best Area for a New School",
        "description": "Prioritizes zones with educational accessibility gaps, green park proximity, and lower pollution/accident stress.",
        "weights": {"school_gap": 0.45, "clean_air": 0.25, "parks": 0.20, "transit": 0.10},
    },
    "green_park": {
        "label": "Best Area for Urban Green Space / Park",
        "description": "Targets zones with low existing park accessibility and elevated PM2.5 / urban heat pressure.",
        "weights": {"park_gap": 0.50, "air_risk_need": 0.35, "traffic_pressure": 0.15},
    },
    "residential_livability": {
        "label": "Best Residential Livability Zone",
        "description": "Balances clean air, healthcare & school proximity, parks, transit, and low congestion.",
        "weights": {"clean_air": 0.25, "hospital": 0.20, "school": 0.20, "parks": 0.20, "transit": 0.15},
    },
    "transit_expansion": {
        "label": "Priority Zone for Public Transit Expansion",
        "description": "Targets high-congestion zones with lower existing public transport accessibility scores.",
        "weights": {"transit_gap": 0.45, "traffic_pressure": 0.40, "air_risk_need": 0.15},
    },
}


def recommend_urban_areas(
    city_id: str,
    objective: str = "new_hospital",
    custom_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Rank zones within a city for a planning objective with transparent multi-criteria explanations."""
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    tr_df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")

    c_acc = acc_df[acc_df["city_id"] == city_id].copy()
    c_aq = aq_df[aq_df["city_id"] == city_id].groupby("zone_id", as_index=False).agg(
        mean_aqi=("indian_aqi", "mean"),
        mean_pm25=("pm2_5", "mean"),
    )
    c_tr = tr_df[(tr_df["city_id"] == city_id) & (tr_df["hour"].isin([9, 18]))].groupby("zone_id", as_index=False).agg(
        peak_vc=("vc_ratio", "mean"),
        peak_vol=("traffic_volume", "mean"),
    )

    merged = c_acc.merge(c_aq, on="zone_id", how="left").merge(c_tr, on="zone_id", how="left")
    merged["mean_aqi"] = merged["mean_aqi"].fillna(100.0)
    merged["peak_vc"] = merged["peak_vc"].fillna(0.75)

    # Normalized sub-criteria (0-100)
    merged["hospital"] = merged["hospital_access_score"]
    merged["hospital_gap"] = 100.0 - merged["hospital_access_score"]
    merged["school"] = merged["school_access_score"]
    merged["school_gap"] = 100.0 - merged["school_access_score"]
    merged["transit"] = merged["transit_access_score"]
    merged["transit_gap"] = 100.0 - merged["transit_access_score"]
    merged["parks"] = merged["park_access_score"]
    merged["park_gap"] = 100.0 - merged["park_access_score"]
    merged["emergency_need"] = 100.0 - merged["emergency_access_score"]
    merged["clean_air"] = np.clip(100.0 * (1.0 - (merged["mean_aqi"] - 25.0) / 300.0), 0.0, 100.0)
    merged["air_risk_need"] = 100.0 - merged["clean_air"]
    merged["traffic_pressure"] = np.clip(merged["peak_vc"] * 85.0, 0.0, 100.0)

    profile = OBJECTIVE_PROFILES.get(objective, OBJECTIVE_PROFILES["new_hospital"])
    weights = custom_weights or profile["weights"]
    w_sum = sum(max(0.0, float(v)) for v in weights.values()) or 1.0
    norm_w = {k: max(0.0, float(v)) / w_sum for k, v in weights.items() if k in merged.columns}

    ranked = []
    for row in merged.itertuples(index=False):
        row_dict = row._asdict()
        score = sum(norm_w[k] * float(row_dict[k]) for k in norm_w)
        drivers = sorted(
            [{"factor": k.replace("_", " ").title(), "contribution": round(norm_w[k] * float(row_dict[k]), 1), "raw_subscore": round(float(row_dict[k]), 1)} for k in norm_w],
            key=lambda x: x["contribution"],
            reverse=True,
        )
        ranked.append({
            "zone_id": row_dict["zone_id"],
            "zone_name": row_dict["zone_name"],
            "zone_type": row_dict["zone_type"],
            "lat": row_dict["lat"],
            "lon": row_dict["lon"],
            "suitability_score": round(score, 1),
            "accessibility_cluster": row_dict.get("accessibility_cluster", "Moderate Transition Zone"),
            "hospital_nearest_km": row_dict["hospital_nearest_km"],
            "school_nearest_km": row_dict["school_nearest_km"],
            "park_nearest_km": row_dict["park_nearest_km"],
            "mean_aqi": round(float(row_dict["mean_aqi"]), 1),
            "peak_vc_ratio": round(float(row_dict["peak_vc"]), 2),
            "drivers": drivers,
            "explanation": (
                f"{row_dict['zone_name']} scores {round(score, 1)}/100 driven primarily by "
                f"{drivers[0]['factor']} ({drivers[0]['raw_subscore']}/100) and "
                f"{drivers[1]['factor']} ({drivers[1]['raw_subscore']}/100)."
                if len(drivers) >= 2 else ""
            ),
        })

    ranked.sort(key=lambda x: x["suitability_score"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return {
        "city_id": city_id,
        "city_name": CITIES[city_id]["name"],
        "objective": objective,
        "objective_label": profile["label"],
        "description": profile["description"],
        "weights": norm_w,
        "ranked_zones": ranked,
        "disclaimer": (
            "Decision-support index derived from OpenStreetMap POI density, zone-level gridded AQI, and benchmark "
            "traffic pressure. Not a substitute for land-parcel zoning, demographic micro-census, or statutory EIA."
        ),
    }


def get_city_anomalies(city_id: str) -> dict[str, Any]:
    """Load Isolation Forest detected anomalies across Air Quality, Traffic, Water & Electricity."""
    aq_anom = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_anomalies.parquet")
    tr_anom = pd.read_parquet(DEMO_DATA_DIR / "traffic_anomalies_demo.parquet")
    wt_anom = pd.read_parquet(DEMO_DATA_DIR / "water_anomalies_demo.parquet")
    en_anom = pd.read_parquet(DEMO_DATA_DIR / "energy_anomalies_demo.parquet")

    def _fmt(df, cols):
        sub = df[df["city_id"] == city_id].head(25)
        return sub[cols].to_dict(orient="records") if not sub.empty else []

    return {
        "city_id": city_id,
        "air_quality": _fmt(aq_anom, ["date", "zone_name", "pm2_5", "pm10", "indian_aqi", "anomaly_score"]),
        "traffic": _fmt(tr_anom, ["date", "hour", "zone_name", "traffic_volume", "vc_ratio", "congestion_level", "anomaly_score"]),
        "water": _fmt(wt_anom, ["date", "water_demand_mld", "water_supply_mld", "temperature_max_c", "anomaly_score"]),
        "energy": _fmt(en_anom, ["date", "electricity_demand_mw", "cooling_degree_days", "temperature_max_c", "anomaly_score"]),
    }


def generate_risk_radar_and_recommendations(city_id: str) -> dict[str, Any]:
    """Generate Urban Risk Radar alerts and Smart City Recommendations grounded in model outputs."""
    aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    tr_df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    wt_df = pd.read_parquet(DEMO_DATA_DIR / "water_demand_daily_demo.parquet")
    en_df = pd.read_parquet(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet")
    ac_df = pd.read_parquet(DEMO_DATA_DIR / "road_accidents_demo.parquet")
    anomalies = get_city_anomalies(city_id)

    alerts = []
    recommendations = []

    # 1. Air Quality Hotspots
    c_aq = aq_df[aq_df["city_id"] == city_id]
    if not c_aq.empty:
        zone_aq = c_aq.groupby("zone_name", as_index=False)["indian_aqi"].mean().sort_values("indian_aqi", ascending=False)
        top_zone = zone_aq.iloc[0]
        sev = "Critical" if top_zone["indian_aqi"] > 220 else ("High" if top_zone["indian_aqi"] > 140 else "Moderate")
        alerts.append({
            "domain": "Air Quality",
            "title": f"Elevated Pollution Hotspot: {top_zone['zone_name']}",
            "severity": sev,
            "severity_score": min(100, int(top_zone["indian_aqi"] / 3.2)),
            "trigger": f"Mean Indian AQI = {top_zone['indian_aqi']:.1f} (Open-Meteo CAMS ~11 km grid); {len(anomalies['air_quality'])} Isolation Forest anomalies flagged.",
        })
        recommendations.append({
            "id": "rec_aq_1",
            "domain": "Environment",
            "priority": "High" if sev in ("Critical", "High") else "Medium",
            "title": f"Expand Continuous Air Monitoring & Dust Mitigation in {top_zone['zone_name']}",
            "reason": f"{top_zone['zone_name']} records the highest average Indian AQI ({top_zone['indian_aqi']:.1f}) in {CITIES[city_id]['name']}.",
            "supporting_indicators": [f"Mean Indian AQI: {top_zone['indian_aqi']:.1f}", f"Anomalous days detected: {len(anomalies['air_quality'])}"],
            "expected_direction": "Lower PM2.5 / PM10 spike intensity and earlier public health advisories.",
            "evidence_limitations": "Derived from ~11 km atmospheric reanalysis grid; verify with ground CAAQMS street monitors before enforcement.",
        })

    # 2. Traffic Congestion Hotspots
    c_tr = tr_df[(tr_df["city_id"] == city_id) & (tr_df["hour"].isin([9, 18]))]
    if not c_tr.empty:
        zone_tr = c_tr.groupby("zone_name", as_index=False).agg(vc=("vc_ratio", "mean"), vol=("traffic_volume", "mean")).sort_values("vc", ascending=False)
        top_tr = zone_tr.iloc[0]
        sev = "Critical" if top_tr["vc"] > 1.05 else ("High" if top_tr["vc"] > 0.85 else "Moderate")
        alerts.append({
            "domain": "Traffic & Mobility",
            "title": f"Peak-Hour Corridor Pressure: {top_tr['zone_name']}",
            "severity": sev,
            "severity_score": min(100, int(top_tr["vc"] * 82)),
            "trigger": f"Peak V/C ratio = {top_tr['vc']:.2f} ({top_tr['vol']:.0f} veh/hr across 09:00 & 18:00 slots).",
        })
        recommendations.append({
            "id": "rec_tr_1",
            "domain": "Mobility",
            "priority": "High" if sev in ("Critical", "High") else "Medium",
            "title": f"Investigate Signal Timing & Transit Feeder Priority in {top_tr['zone_name']}",
            "reason": f"Recurring peak-hour volume-to-capacity ratio reaches {top_tr['vc']:.2f} in {top_tr['zone_name']}.",
            "supporting_indicators": [f"Peak V/C ratio: {top_tr['vc']:.2f}", f"Peak volume: {top_tr['vol']:.0f} veh/hr"],
            "expected_direction": "Reduced peak congestion duration and lower idling tailpipe emissions.",
            "evidence_limitations": "Based on calibrated commuter benchmark anchored to OSM road capacity; validate with local ATC loop counts.",
        })

    # 3. Road Safety Risk
    c_ac = ac_df[ac_df["city_id"] == city_id]
    if not c_ac.empty:
        high_segs = c_ac[c_ac["accident_risk_class"] == "High"]
        share = 100.0 * len(high_segs) / len(c_ac)
        alerts.append({
            "domain": "Road Safety",
            "title": f"High-Risk Road Segment Concentration ({share:.1f}%)",
            "severity": "High" if share > 25 else "Moderate",
            "severity_score": min(100, int(share * 2.4)),
            "trigger": f"{len(high_segs)} modeled arterial segments show High risk class, concentrated in Dark-Unlit / Heavy Rain conditions.",
        })
        recommendations.append({
            "id": "rec_safe_1",
            "domain": "Road Safety",
            "priority": "High" if share > 25 else "Medium",
            "title": "Audit Street Lighting & Junction Geometry on High-Risk Arterials",
            "reason": "Trained classifier identifies unlit night conditions and high junction density as top predictors of High accident risk.",
            "supporting_indicators": [f"High-risk segments: {len(high_segs)} ({share:.1f}%)"],
            "expected_direction": "Lower night-time collision probability and safer pedestrian crossings.",
            "evidence_limitations": "Modeled risk score from benchmark road attributes; not equivalent to police FIR black-spot certification.",
        })

    # 4. Water Stress & Anomalies
    c_wt = wt_df[wt_df["city_id"] == city_id]
    if not c_wt.empty:
        deficit_days = int((c_wt["supply_demand_gap_mld"] > 0).sum())
        max_stress = float(c_wt["water_stress_ratio"].max())
        alerts.append({
            "domain": "Water Utility",
            "title": f"Water Supply-Demand Pressure ({deficit_days} deficit days observed)",
            "severity": "High" if deficit_days > 150 or max_stress > 1.15 else "Moderate",
            "severity_score": min(100, int(max_stress * 70)),
            "trigger": f"Peak stress ratio {max_stress:.2f}; {len(anomalies['water'])} demand anomalies flagged by Isolation Forest.",
        })
        recommendations.append({
            "id": "rec_wt_1",
            "domain": "Water",
            "priority": "High" if deficit_days > 150 else "Medium",
            "title": "Audit Non-Revenue Water Leaks & Summer Peak Buffer Storage",
            "reason": f"{deficit_days} days exceeded nominal supply capacity, with {len(anomalies['water'])} anomalous spikes detected.",
            "supporting_indicators": [f"Deficit days: {deficit_days}", f"Max stress ratio: {max_stress:.2f}"],
            "expected_direction": "Reduced supply-demand deficit during peak summer months.",
            "evidence_limitations": "Anchored to real ERA5 weather & city supply norms; requires utility SCADA metering for zone-level pipe isolation.",
        })

    # 5. Electricity Load Spikes
    c_en = en_df[en_df["city_id"] == city_id]
    if not c_en.empty:
        peak_mw = float(c_en["electricity_demand_mw"].max())
        mean_mw = float(c_en["electricity_demand_mw"].mean())
        alerts.append({
            "domain": "Energy Grid",
            "title": f"Cooling-Driven Electricity Peak ({peak_mw:.0f} MW vs {mean_mw:.0f} MW avg)",
            "severity": "High" if peak_mw / max(mean_mw, 1) > 1.25 else "Moderate",
            "severity_score": min(100, int((peak_mw / max(mean_mw, 1)) * 58)),
            "trigger": f"{len(anomalies['energy'])} grid load anomalies detected during high cooling-degree-day episodes.",
        })

    # 6. Facility Accessibility Gaps (100% REAL OSM)
    c_acc = acc_df[acc_df["city_id"] == city_id]
    if not c_acc.empty:
        underserved = c_acc.sort_values("overall_accessibility_score").iloc[0]
        alerts.append({
            "domain": "Infrastructure Access",
            "title": f"Underserved Facility Zone: {underserved['zone_name']}",
            "severity": "High" if underserved["overall_accessibility_score"] < 45 else "Moderate",
            "severity_score": int(100 - underserved["overall_accessibility_score"]),
            "trigger": f"OSM accessibility score = {underserved['overall_accessibility_score']}/100 (Cluster: {underserved.get('accessibility_cluster', 'N/A')}).",
        })
        recommendations.append({
            "id": "rec_acc_1",
            "domain": "Healthcare & Parks",
            "priority": "High" if underserved["hospital_access_score"] < 50 else "Medium",
            "title": f"Prioritize Healthcare & Park Infrastructure in {underserved['zone_name']}",
            "reason": f"KMeans geospatial clustering flags {underserved['zone_name']} with the lowest facility score ({underserved['overall_accessibility_score']}/100).",
            "supporting_indicators": [
                f"Hospital access: {underserved['hospital_access_score']}/100 (nearest {underserved['hospital_nearest_km']} km)",
                f"Park access: {underserved['park_access_score']}/100",
            ],
            "expected_direction": "Improved emergency response equity and reduced travel distance for residents.",
            "evidence_limitations": "Derived from OpenStreetMap crowd-mapped POIs; does not measure facility bed capacity or staffing.",
        })

    alerts.sort(key=lambda a: a["severity_score"], reverse=True)
    return {
        "city_id": city_id,
        "city_name": CITIES[city_id]["name"],
        "risk_alerts": alerts,
        "recommendations": recommendations,
        "anomaly_counts": {k: len(v) for k, v in anomalies.items() if k != "city_id"},
    }
