"""Calibrated multi-city benchmark datasets (stored strictly in data/demo/) anchored to real weather, OSM roads & city populations.

EXPLICIT PROVENANCE NOTICE:
Open Indian municipal portals do not publish free, uniform hourly loop-detector traffic counts,
hourly SCADA water demand, or hourly feeder MW curves across all 6 cities. These benchmark
datasets anchor their exogenous drivers to REAL Open-Meteo weather, REAL OpenStreetMap road
density/lanes, and REAL Census/UN city populations so ML pipelines can be trained, validated,
and demonstrated end-to-end without mixing synthetic targets into real-only tables in data/processed/.
"""

import numpy as np
import pandas as pd

from config import CITIES, DEMO_DATA_DIR, PROCESSED_DATA_DIR

# Major Indian national & regional holiday dates (2024-2026)
INDIAN_HOLIDAYS = {
    "2024-01-26", "2024-03-25", "2024-04-11", "2024-08-15", "2024-10-02", "2024-10-31", "2024-11-01", "2024-12-25",
    "2025-01-26", "2025-03-14", "2025-03-31", "2025-08-15", "2025-10-02", "2025-10-20", "2025-10-21", "2025-12-25",
    "2026-01-26", "2026-03-04", "2026-03-21", "2026-08-15", "2026-10-02", "2026-11-08", "2026-12-25",
}

ZONE_TRAFFIC_MULTIPLIER = {
    "Commercial Core": 1.35,
    "Heritage Financial Core": 1.32,
    "Administrative Core": 1.25,
    "Civic & Educational Core": 1.20,
    "Central Urban Core": 1.28,
    "Port & Historic Core": 1.24,
    "Commercial & Transit Hub": 1.38,
    "IT Corridor": 1.30,
    "IT Park Corridor": 1.28,
    "Cyberabad IT Corridor": 1.32,
    "IT Expressway": 1.26,
    "Transit & Industrial": 1.25,
    "Industrial & Residential": 1.15,
    "Industrial & Port": 1.18,
    "Industrial & Planned Residential": 1.12,
    "Industrial & Coastal": 1.10,
    "Industrial & Transit": 1.22,
    "Industrial Hub": 1.20,
    "Manufacturing Belt": 1.16,
    "Dense Mixed Urban": 1.24,
    "High-Density Residential": 1.14,
    "Historic High-Density": 1.22,
    "Mixed Residential": 1.08,
    "Twin City Transit Hub": 1.18,
    "Airport & Tech Hub": 1.15,
    "Township & Industrial": 1.05,
    "Tech & Peri-Urban": 1.06,
    "Fast-Growing Residential": 1.08,
    "Institutional & Green": 0.92,
    "Institutional & Flood-Prone": 1.05,
    "Planned Sub-City": 0.96,
    "Suburban Growth": 0.95,
    "Residential Expansion": 0.94,
    "Suburban & National Park Edge": 0.90,
    "Eastern Suburbs": 1.02,
    "Peri-Urban Belt": 0.88,
}

# Realistic city utility baselines (MLD water supply capacity & average MW power base)
CITY_UTILITY_BASE = {
    "bengaluru": {"water_supply_mld": 1520.0, "elec_base_mw": 3150.0},
    "delhi": {"water_supply_mld": 4350.0, "elec_base_mw": 5600.0},
    "mumbai": {"water_supply_mld": 3950.0, "elec_base_mw": 3700.0},
    "pune": {"water_supply_mld": 1580.0, "elec_base_mw": 1650.0},
    "hyderabad": {"water_supply_mld": 2150.0, "elec_base_mw": 2700.0},
    "chennai": {"water_supply_mld": 1150.0, "elec_base_mw": 2450.0},
}


def build_calibrated_benchmarks() -> dict[str, pd.DataFrame]:
    """Generate weather- & OSM-anchored benchmark datasets in data/demo/."""
    wx_path = PROCESSED_DATA_DIR / "weather_daily.parquet"
    acc_path = PROCESSED_DATA_DIR / "zone_accessibility.parquet"
    growth_path = PROCESSED_DATA_DIR / "city_urban_growth.parquet"

    if not wx_path.exists():
        raise FileNotFoundError("Run weather ingestion before building calibrated benchmarks.")

    wx_df = pd.read_parquet(wx_path)
    wx_df["date"] = pd.to_datetime(wx_df["date"])
    acc_df = pd.read_parquet(acc_path) if acc_path.exists() else pd.DataFrame()
    growth_df = pd.read_parquet(growth_path) if growth_path.exists() else pd.DataFrame()

    rng = np.random.default_rng(42)

    # 1. Traffic Zone Hourly Benchmark (2025 full year across 6 cities x 6 zones, sampled 6 representative hours/day = ~78,840 rows)
    # Using 6 key diurnal slots (02:00, 07:00, 09:00, 14:00, 18:00, 21:00) keeps size compact while capturing full rush-hour & off-peak dynamics!
    wx_2025 = wx_df[wx_df["date"] >= "2025-01-01"].copy()
    sample_hours = [2, 7, 9, 13, 18, 21]
    traffic_rows = []

    acc_lookup = {}
    if not acc_df.empty:
        for row in acc_df.itertuples(index=False):
            acc_lookup[row.zone_id] = {
                "roads_3km": max(15, row.major_roads_within_3km),
                "avg_lanes": max(1.5, row.avg_road_lanes_3km),
                "transit_score": row.transit_access_score,
            }

    for city_id, city in CITIES.items():
        c_wx = wx_2025[wx_2025["city_id"] == city_id]
        city_scale = (city["census_pop_2011"] / 8_500_000) ** 0.35
        for zone in city["zones"]:
            z_info = acc_lookup.get(zone["id"], {"roads_3km": 60, "avg_lanes": 2.2, "transit_score": 55.0})
            z_mult = ZONE_TRAFFIC_MULTIPLIER.get(zone["type"], 1.05)
            road_cap = round(1400 * z_info["avg_lanes"] * (0.85 + 0.002 * z_info["roads_3km"]), 0)

            for r in c_wx.itertuples(index=False):
                d_str = r.date.strftime("%Y-%m-%d")
                dow = r.date.weekday()
                is_weekend = int(dow >= 5)
                is_holiday = int(d_str in INDIAN_HOLIDAYS)
                rain = float(r.precipitation_sum or 0.0)
                temp = float(r.temperature_2m_mean or 27.0)

                for hr in sample_hours:
                    # Diurnal profile
                    if hr == 2:
                        diurnal = 0.22
                    elif hr == 7:
                        diurnal = 0.62 if not is_weekend else 0.35
                    elif hr == 9:
                        diurnal = 1.05 if (not is_weekend and not is_holiday) else 0.58
                    elif hr == 13:
                        diurnal = 0.76
                    elif hr == 18:
                        diurnal = 1.18 if (not is_weekend and not is_holiday) else 0.85
                    else:
                        diurnal = 0.72 if not is_weekend else 0.78

                    rain_slowdown = 1.0 + min(0.25, rain * 0.008)
                    transit_relief = 1.0 - 0.0012 * (z_info["transit_score"] - 50.0)
                    base_vol = road_cap * 0.68 * city_scale * z_mult * diurnal * transit_relief
                    vol = max(120.0, base_vol * (1.0 + rng.normal(0.0, 0.06)) * (1.0 + (0.04 if rain > 10 else 0.0)))
                    effective_cap = road_cap / rain_slowdown
                    vc_ratio = vol / max(effective_cap, 1.0)

                    # Inject occasional realistic event/bottleneck anomalies (~1.5%)
                    if rng.random() < 0.015:
                        vol *= rng.uniform(1.32, 1.55)
                        vc_ratio = vol / max(effective_cap, 1.0)

                    if vc_ratio < 0.55:
                        cong = "Low"
                    elif vc_ratio < 0.80:
                        cong = "Moderate"
                    elif vc_ratio < 1.02:
                        cong = "High"
                    else:
                        cong = "Severe"

                    traffic_rows.append({
                        "city_id": city_id,
                        "city_name": city["name"],
                        "zone_id": zone["id"],
                        "zone_name": zone["name"],
                        "zone_type": zone["type"],
                        "lat": zone["lat"],
                        "lon": zone["lon"],
                        "date": r.date,
                        "hour": hr,
                        "day_of_week": dow,
                        "month": r.date.month,
                        "is_weekend": is_weekend,
                        "is_holiday": is_holiday,
                        "temperature_c": round(temp, 2),
                        "precipitation_mm": round(rain, 2),
                        "nearby_major_roads": z_info["roads_3km"],
                        "avg_road_lanes": z_info["avg_lanes"],
                        "road_capacity": road_cap,
                        "traffic_volume": round(vol, 1),
                        "vc_ratio": round(vc_ratio, 3),
                        "congestion_level": cong,
                        "provenance": "CALIBRATED_BENCHMARK_DEMO",
                    })

    traffic_df = pd.DataFrame(traffic_rows)
    traffic_df.to_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet", index=False)

    # 2. Water Demand & Electricity Demand Daily Benchmarks (2023-2025, anchored to real daily weather + city population)
    water_rows = []
    energy_rows = []
    pop_lookup = {}
    if not growth_df.empty:
        for r in growth_df.itertuples(index=False):
            pop_lookup[(r.city_id, int(r.year))] = r.population

    for city_id, city in CITIES.items():
        c_wx = wx_df[wx_df["city_id"] == city_id].sort_values("date")
        base_info = CITY_UTILITY_BASE[city_id]

        for r in c_wx.itertuples(index=False):
            yr = r.date.year
            pop = pop_lookup.get((city_id, yr), pop_lookup.get((city_id, 2025), city["census_pop_2011"] * 1.4))
            temp = float(r.temperature_2m_mean or 26.5)
            temp_max = float(r.temperature_2m_max or temp + 4.0)
            hum = float(r.relative_humidity_2m_mean or 62.0)
            rain = float(r.precipitation_sum or 0.0)
            dow = r.date.weekday()
            is_weekend = int(dow >= 5)
            month = r.date.month
            season = "Winter" if month in (12, 1, 2) else ("Summer" if month in (3, 4, 5) else ("Monsoon" if month in (6, 7, 8, 9) else "Post-Monsoon"))

            # Water model: population * LPCD * temperature elasticity - monsoon offset
            pop_factor = pop / pop_lookup.get((city_id, 2024), pop)
            supply_mld = base_info["water_supply_mld"] * (1.0 + 0.015 * (yr - 2023))
            temp_elasticity = 1.0 + max(0.0, (temp - 24.0)) * 0.014
            rain_offset = 1.0 - min(0.08, rain * 0.0018)
            seasonal_w = 1.06 if season == "Summer" else (0.95 if season == "Monsoon" else 1.0)
            water_demand = base_info["water_supply_mld"] * 0.96 * pop_factor * temp_elasticity * rain_offset * seasonal_w * (1.0 + rng.normal(0.0, 0.025))

            is_water_anomaly = 0
            if rng.random() < 0.018:
                water_demand *= rng.uniform(1.18, 1.32)
                is_water_anomaly = 1

            gap = water_demand - supply_mld
            water_rows.append({
                "city_id": city_id,
                "city_name": city["name"],
                "date": r.date,
                "year": yr,
                "month": month,
                "day_of_week": dow,
                "season": season,
                "population": round(pop),
                "temperature_mean_c": round(temp, 2),
                "temperature_max_c": round(temp_max, 2),
                "humidity_pct": round(hum, 1),
                "rainfall_mm": round(rain, 2),
                "water_supply_mld": round(supply_mld, 1),
                "water_demand_mld": round(water_demand, 1),
                "supply_demand_gap_mld": round(gap, 1),
                "water_stress_ratio": round(water_demand / max(supply_mld, 1.0), 3),
                "known_anomaly_event": is_water_anomaly,
                "provenance": "CALIBRATED_BENCHMARK_DEMO",
            })

            # Electricity model: base MW + cooling degree days + humidity discomfort + weekday commercial load
            cdd = max(0.0, temp - 23.5)
            hdd = max(0.0, 18.0 - temp)
            weekday_mult = 0.91 if is_weekend else 1.04
            elec_mw = base_info["elec_base_mw"] * pop_factor * weekday_mult * (1.0 + 0.022 * (cdd ** 1.18) + 0.008 * hdd + 0.0015 * max(0.0, hum - 65.0))
            elec_mw *= (1.0 + rng.normal(0.0, 0.028))

            is_elec_anomaly = 0
            if rng.random() < 0.018:
                elec_mw *= rng.uniform(1.20, 1.35)
                is_elec_anomaly = 1

            energy_rows.append({
                "city_id": city_id,
                "city_name": city["name"],
                "date": r.date,
                "year": yr,
                "month": month,
                "day_of_week": dow,
                "is_weekend": is_weekend,
                "season": season,
                "population": round(pop),
                "temperature_mean_c": round(temp, 2),
                "temperature_max_c": round(temp_max, 2),
                "humidity_pct": round(hum, 1),
                "rainfall_mm": round(rain, 2),
                "cooling_degree_days": round(cdd, 2),
                "electricity_demand_mw": round(elec_mw, 1),
                "electricity_consumption_mwh": round(elec_mw * 24.0, 1),
                "known_anomaly_event": is_elec_anomaly,
                "provenance": "CALIBRATED_BENCHMARK_DEMO",
            })

    water_df = pd.DataFrame(water_rows)
    energy_df = pd.DataFrame(energy_rows)
    water_df.to_parquet(DEMO_DATA_DIR / "water_demand_daily_demo.parquet", index=False)
    energy_df.to_parquet(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet", index=False)

    # 3. Road Accident Risk Benchmark (anchored to real OSM roads & real weather regimes)
    roads_path = PROCESSED_DATA_DIR / "osm_roads.parquet"
    roads_df = pd.read_parquet(roads_path) if roads_path.exists() else pd.DataFrame()
    acc_rows = []
    road_types = ["motorway", "trunk", "primary", "secondary"]
    lighting_opts = ["Daylight", "Dusk/Dawn", "Dark - Lit", "Dark - Unlit"]
    weather_opts = ["Clear", "Rainy", "Fog/Haze", "Heavy Rain"]

    for city_id, city in CITIES.items():
        c_roads = roads_df[roads_df["city_id"] == city_id] if not roads_df.empty else pd.DataFrame()
        # Sample up to 350 real road segments per city (or synthesize zone anchors if OSM empty)
        if not c_roads.empty:
            sample_roads = c_roads.sample(n=min(350, len(c_roads)), random_state=42)
            road_records = list(sample_roads.itertuples(index=False))
        else:
            road_records = []

        for idx in range(900):
            if road_records:
                rr = road_records[idx % len(road_records)]
                r_lat, r_lon = rr.lat, rr.lon
                r_name = rr.road_name
                r_type = rr.highway_type if rr.highway_type in road_types else "secondary"
                lanes = int(rr.lanes)
            else:
                z = city["zones"][idx % len(city["zones"])]
                r_lat = z["lat"] + rng.normal(0, 0.015)
                r_lon = z["lon"] + rng.normal(0, 0.015)
                r_name = f"{z['name']} Corridor #{idx}"
                r_type = road_types[idx % len(road_types)]
                lanes = int(rng.choice([2, 4, 6]))

            lighting = str(rng.choice(lighting_opts, p=[0.48, 0.14, 0.26, 0.12]))
            wx_cond = str(rng.choice(weather_opts, p=[0.62, 0.20, 0.10, 0.08]))
            hour = int(rng.choice([8, 10, 14, 18, 21, 23]))
            is_peak = int(hour in (8, 10, 18, 21))
            junction_density = float(np.clip(rng.normal(4.5, 2.0), 1.0, 10.0))
            speed_limit = 80 if r_type == "motorway" else (65 if r_type == "trunk" else (50 if r_type == "primary" else 40))

            # Latent hazard score combining physical risk factors
            logit = -2.2
            logit += {"motorway": 0.95, "trunk": 0.85, "primary": 0.55, "secondary": 0.25}[r_type]
            logit += {"Daylight": 0.0, "Dusk/Dawn": 0.45, "Dark - Lit": 0.35, "Dark - Unlit": 1.15}[lighting]
            logit += {"Clear": 0.0, "Rainy": 0.55, "Fog/Haze": 0.75, "Heavy Rain": 1.05}[wx_cond]
            logit += 0.35 * is_peak + 0.12 * (junction_density - 4.0) - 0.08 * (lanes - 2)
            logit += rng.normal(0, 0.35)

            risk_prob = float(1.0 / (1.0 + np.exp(-logit)))
            if risk_prob < 0.38:
                risk_cat = "Low"
            elif risk_prob < 0.66:
                risk_cat = "Moderate"
            else:
                risk_cat = "High"

            # Historical frequency correlated with risk but noisier (distinguishing historical count vs predicted risk)
            hist_count = int(rng.poisson(lam=max(0.4, risk_prob * 6.5)))

            acc_rows.append({
                "city_id": city_id,
                "city_name": city["name"],
                "road_name": r_name,
                "road_type": r_type,
                "lanes": lanes,
                "speed_limit_kmh": speed_limit,
                "junction_density": round(junction_density, 2),
                "lighting_condition": lighting,
                "weather_condition": wx_cond,
                "hour": hour,
                "is_peak_hour": is_peak,
                "lat": round(float(r_lat), 6),
                "lon": round(float(r_lon), 6),
                "historical_accident_count": hist_count,
                "accident_risk_score": round(risk_prob, 3),
                "accident_risk_class": risk_cat,
                "provenance": "CALIBRATED_BENCHMARK_DEMO",
            })

    accidents_df = pd.DataFrame(acc_rows)
    accidents_df.to_parquet(DEMO_DATA_DIR / "road_accidents_demo.parquet", index=False)

    return {
        "traffic": traffic_df,
        "water": water_df,
        "energy": energy_df,
        "accidents": accidents_df,
    }
