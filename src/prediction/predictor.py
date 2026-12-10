"""Unified ML Inference Engine loading trained models & encoders for live predictions and 7-day forecasts."""

from functools import lru_cache
from datetime import datetime, timedelta
import time
import joblib
import numpy as np
import pandas as pd

from config import CITIES, DEMO_DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from src.data_ingestion.weather_air_quality import fetch_live_forecast
from src.data_store import load_parquet_cached
from src.utils import compute_cpcb_indian_aqi


@lru_cache(maxsize=24)
def _load_artifact(rel_path: str):
    return joblib.load(MODELS_DIR / rel_path)


def _load_df(path_str: str) -> pd.DataFrame:
    return load_parquet_cached(path_str)


_FORECAST_CACHE: dict[str, tuple[float, dict]] = {}


@lru_cache(maxsize=128)
def get_city_baseline_context(city_id: str, zone_id: str | None = None) -> dict:
    """Return latest observed real & benchmark values for a city/zone as inference context."""
    aq_df = _load_df(str(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet"))
    wx_df = _load_df(str(PROCESSED_DATA_DIR / "weather_daily.parquet"))
    tr_df = _load_df(str(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet"))
    wt_df = _load_df(str(DEMO_DATA_DIR / "water_demand_daily_demo.parquet"))
    en_df = _load_df(str(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet"))
    gr_df = _load_df(str(PROCESSED_DATA_DIR / "city_urban_growth.parquet"))
    acc_df = _load_df(str(PROCESSED_DATA_DIR / "zone_accessibility.parquet"))

    if zone_id is None:
        zone_id = CITIES[city_id]["zones"][0]["id"]

    c_aq = aq_df[(aq_df["city_id"] == city_id) & (aq_df["zone_id"] == zone_id)].sort_values("date")
    c_wx = wx_df[wx_df["city_id"] == city_id].sort_values("date")
    c_tr = tr_df[(tr_df["city_id"] == city_id) & (tr_df["zone_id"] == zone_id)].sort_values(["date", "hour"])
    c_wt = wt_df[wt_df["city_id"] == city_id].sort_values("date")
    c_en = en_df[en_df["city_id"] == city_id].sort_values("date")
    c_gr = gr_df[gr_df["city_id"] == city_id].sort_values("year")
    c_ac = acc_df[(acc_df["city_id"] == city_id) & (acc_df["zone_id"] == zone_id)]

    latest_aq = c_aq.iloc[-1].to_dict() if not c_aq.empty else {}
    latest_wx = c_wx.iloc[-1].to_dict() if not c_wx.empty else {}
    latest_wt = c_wt.iloc[-1].to_dict() if not c_wt.empty else {}
    latest_en = c_en.iloc[-1].to_dict() if not c_en.empty else {}
    latest_gr = c_gr.iloc[-1].to_dict() if not c_gr.empty else {}
    zone_ac = c_ac.iloc[0].to_dict() if not c_ac.empty else {}

    return {
        "city": CITIES[city_id],
        "zone_id": zone_id,
        "latest_aq": latest_aq,
        "aq_roll3_pm25": float(c_aq["pm2_5"].tail(3).mean()) if not c_aq.empty else 40.0,
        "aq_roll7_pm25": float(c_aq["pm2_5"].tail(7).mean()) if not c_aq.empty else 40.0,
        "aq_roll3_pm10": float(c_aq["pm10"].tail(3).mean()) if not c_aq.empty else 75.0,
        "aq_roll7_pm10": float(c_aq["pm10"].tail(7).mean()) if not c_aq.empty else 75.0,
        "aq_roll3_aqi": float(c_aq["indian_aqi"].tail(3).mean()) if not c_aq.empty else 95.0,
        "aq_roll7_aqi": float(c_aq["indian_aqi"].tail(7).mean()) if not c_aq.empty else 95.0,
        "latest_wx": latest_wx,
        "traffic_mean_by_hr": c_tr.groupby("hour")["traffic_volume"].mean().to_dict() if not c_tr.empty else {},
        "road_capacity": float(c_tr["road_capacity"].iloc[-1]) if not c_tr.empty else 3000.0,
        "nearby_major_roads": int(c_tr["nearby_major_roads"].iloc[-1]) if not c_tr.empty else 50,
        "avg_road_lanes": float(c_tr["avg_road_lanes"].iloc[-1]) if not c_tr.empty else 2.0,
        "latest_wt": latest_wt,
        "wt_roll7": float(c_wt["water_demand_mld"].tail(7).mean()) if not c_wt.empty else 1500.0,
        "latest_en": latest_en,
        "en_roll7": float(c_en["electricity_demand_mw"].tail(7).mean()) if not c_en.empty else 2800.0,
        "latest_gr": latest_gr,
        "zone_ac": zone_ac,
    }


def predict_air_quality(
    city_id: str,
    zone_id: str,
    pm25_now: float,
    pm10_now: float,
    no2_now: float,
    temp_c: float,
    humidity_pct: float,
    precip_mm: float,
    wind_kmh: float,
) -> dict:
    ctx = get_city_baseline_context(city_id, zone_id)
    enc = _load_artifact("air_quality/encoders.joblib")
    zone = next((z for z in CITIES[city_id]["zones"] if z["id"] == zone_id), CITIES[city_id]["zones"][0])
    laq = ctx["latest_aq"]
    aqi_now, _ = compute_cpcb_indian_aqi(pm25_now, pm10_now, no2_now, laq.get("so2", 8.0), laq.get("co_ug_m3", 400.0) / 1000.0, laq.get("o3", 45.0))

    now = datetime.now()
    doy = now.timetuple().tm_yday
    row = pd.DataFrame([{
        "city_code": int(enc["city_encoder"].transform([city_id])[0]),
        "zone_code": int(enc["zone_encoder"].transform([zone_id])[0]),
        "lat": zone["lat"],
        "lon": zone["lon"],
        "pm2_5": pm25_now,
        "pm10": pm10_now,
        "no2": no2_now,
        "so2": float(laq.get("so2", 8.0)),
        "o3": float(laq.get("o3", 45.0)),
        "dust": float(laq.get("dust", 15.0)),
        "indian_aqi": aqi_now,
        "pm25_lag1": float(laq.get("pm2_5", pm25_now)),
        "pm25_lag2": float(ctx["aq_roll3_pm25"]),
        "pm25_roll3": float(ctx["aq_roll3_pm25"]),
        "pm25_roll7": float(ctx["aq_roll7_pm25"]),
        "pm10_lag1": float(laq.get("pm10", pm10_now)),
        "pm10_lag2": float(ctx["aq_roll3_pm10"]),
        "pm10_roll3": float(ctx["aq_roll3_pm10"]),
        "pm10_roll7": float(ctx["aq_roll7_pm10"]),
        "no2_lag1": float(laq.get("no2", no2_now)),
        "o3_lag1": float(laq.get("o3", 45.0)),
        "aqi_lag1": float(laq.get("indian_aqi", aqi_now)),
        "aqi_lag2": float(ctx["aq_roll3_aqi"]),
        "aqi_roll3": float(ctx["aq_roll3_aqi"]),
        "aqi_roll7": float(ctx["aq_roll7_aqi"]),
        "temperature_2m_mean": temp_c,
        "relative_humidity_2m_mean": humidity_pct,
        "precipitation_sum": precip_mm,
        "wind_speed_10m_max": wind_kmh,
        "surface_pressure_mean": float(ctx["latest_wx"].get("surface_pressure_mean", 960.0)),
        "sin_doy": float(np.sin(2 * np.pi * doy / 365.25)),
        "cos_doy": float(np.cos(2 * np.pi * doy / 365.25)),
        "month": now.month,
        "day_of_week": now.weekday(),
    }])

    m_pm25 = _load_artifact("air_quality/best_pm25_next_day.joblib")
    m_pm10 = _load_artifact("air_quality/best_pm10_next_day.joblib")
    m_aqi = _load_artifact("air_quality/best_indian_aqi_next_day.joblib")
    m_clf = _load_artifact("air_quality/best_aqi_classifier.joblib")
    cat_le = _load_artifact("air_quality/aqi_cat_encoder.joblib")

    pred_pm25 = max(2.0, float(m_pm25.predict(row)[0]))
    pred_pm10 = max(5.0, float(m_pm10.predict(row)[0]))
    pred_aqi = max(5.0, float(m_aqi.predict(row)[0]))
    cat_idx = int(m_clf.predict(row)[0])
    cat_label = str(cat_le.inverse_transform([cat_idx])[0])

    return {
        "predicted_pm25": round(pred_pm25, 2),
        "predicted_pm10": round(pred_pm10, 2),
        "predicted_indian_aqi": round(pred_aqi, 1),
        "predicted_category": cat_label,
        "current_cpcb_aqi": round(aqi_now, 1),
    }


def predict_traffic(
    city_id: str,
    zone_id: str,
    hour: int,
    day_of_week: int,
    is_holiday: int,
    temp_c: float,
    precip_mm: float,
) -> dict:
    ctx = get_city_baseline_context(city_id, zone_id)
    enc = _load_artifact("traffic/encoders.joblib")
    zone = next((z for z in CITIES[city_id]["zones"] if z["id"] == zone_id), CITIES[city_id]["zones"][0])

    # Map arbitrary hour to nearest modeled slot mean for lagged baseline
    hr_means = ctx["traffic_mean_by_hr"]
    nearest_hr = min(hr_means.keys(), key=lambda h: abs(h - hour)) if hr_means else 9
    base_hr_vol = float(hr_means.get(nearest_hr, ctx["road_capacity"] * 0.65))

    row = pd.DataFrame([{
        "city_code": int(enc["city_encoder"].transform([city_id])[0]),
        "zone_code": int(enc["zone_encoder"].transform([zone_id])[0]),
        "zone_type_code": int(enc["ztype_encoder"].transform([zone["type"]])[0]),
        "lat": zone["lat"],
        "lon": zone["lon"],
        "hour": int(hour),
        "sin_hour": float(np.sin(2 * np.pi * hour / 24.0)),
        "cos_hour": float(np.cos(2 * np.pi * hour / 24.0)),
        "day_of_week": int(day_of_week),
        "month": datetime.now().month,
        "is_weekend": int(day_of_week >= 5),
        "is_holiday": int(is_holiday),
        "temperature_c": float(temp_c),
        "precipitation_mm": float(precip_mm),
        "nearby_major_roads": ctx["nearby_major_roads"],
        "avg_road_lanes": ctx["avg_road_lanes"],
        "road_capacity": ctx["road_capacity"],
        "vol_prev_day_same_hr": base_hr_vol,
        "vol_roll7_same_hr": base_hr_vol,
    }])

    m_vol = _load_artifact("traffic/best_traffic_volume.joblib")
    m_cong = _load_artifact("traffic/best_congestion_classifier.joblib")

    pred_vol = max(80.0, float(m_vol.predict(row)[0]))
    cong_idx = int(m_cong.predict(row)[0])
    cong_probs = m_cong.predict_proba(row)[0]
    cong_labels = ["Low", "Moderate", "High", "Severe"]

    return {
        "predicted_traffic_volume": round(pred_vol, 1),
        "road_capacity": ctx["road_capacity"],
        "vc_ratio": round(pred_vol / max(ctx["road_capacity"], 1.0), 3),
        "predicted_congestion": cong_labels[cong_idx],
        "class_probabilities": {lbl: round(float(p), 3) for lbl, p in zip(cong_labels, cong_probs)},
    }


def predict_accident_risk(
    city_id: str,
    road_type: str,
    lanes: int,
    speed_limit_kmh: int,
    junction_density: float,
    lighting_condition: str,
    weather_condition: str,
    hour: int,
) -> dict:
    enc = _load_artifact("road_safety/encoders.joblib" if False else "accident/encoders.joblib")
    city = CITIES[city_id]

    row = pd.DataFrame([{
        "city_id_code": int(enc["city_id"].transform([city_id])[0]),
        "road_type_code": int(enc["road_type"].transform([road_type])[0]),
        "lighting_condition_code": int(enc["lighting_condition"].transform([lighting_condition])[0]),
        "weather_condition_code": int(enc["weather_condition"].transform([weather_condition])[0]),
        "lanes": int(lanes),
        "speed_limit_kmh": int(speed_limit_kmh),
        "junction_density": float(junction_density),
        "hour": int(hour),
        "is_peak_hour": int(hour in (8, 9, 10, 17, 18, 19, 20, 21)),
        "lat": city["lat"],
        "lon": city["lon"],
    }])
    mdl = _load_artifact("accident/best_accident_risk.joblib")
    cls_idx = int(mdl.predict(row)[0])
    probs = mdl.predict_proba(row)[0]
    labels = ["Low", "Moderate", "High"]
    return {
        "predicted_risk_class": labels[cls_idx],
        "high_risk_probability": round(float(probs[2]), 3),
        "class_probabilities": {lbl: round(float(p), 3) for lbl, p in zip(labels, probs)},
    }


def predict_water_demand(
    city_id: str,
    month: int,
    season: str,
    temp_mean_c: float,
    temp_max_c: float,
    humidity_pct: float,
    rainfall_mm: float,
    population_multiplier: float = 1.0,
) -> dict:
    ctx = get_city_baseline_context(city_id)
    enc = _load_artifact("water/encoders.joblib")
    pop = float(ctx["latest_gr"].get("population", 10_000_000)) * population_multiplier
    lag1 = float(ctx["latest_wt"].get("water_demand_mld", ctx["wt_roll7"])) * population_multiplier
    roll7 = float(ctx["wt_roll7"]) * population_multiplier

    row = pd.DataFrame([{
        "city_code": int(enc["city_encoder"].transform([city_id])[0]),
        "season_code": int(enc["season_encoder"].transform([season])[0]),
        "month": int(month),
        "day_of_week": datetime.now().weekday(),
        "population": pop,
        "temperature_mean_c": float(temp_mean_c),
        "temperature_max_c": float(temp_max_c),
        "humidity_pct": float(humidity_pct),
        "rainfall_mm": float(rainfall_mm),
        "water_lag1": lag1,
        "water_roll7": roll7,
    }])
    mdl = _load_artifact("water/best_water_demand.joblib")
    pred_mld = max(100.0, float(mdl.predict(row)[0]))
    supply = float(ctx["latest_wt"].get("water_supply_mld", pred_mld))
    return {
        "predicted_water_demand_mld": round(pred_mld, 1),
        "current_supply_capacity_mld": round(supply, 1),
        "supply_demand_gap_mld": round(pred_mld - supply, 1),
        "stress_ratio": round(pred_mld / max(supply, 1.0), 3),
    }


def predict_electricity_demand(
    city_id: str,
    month: int,
    season: str,
    is_weekend: int,
    temp_mean_c: float,
    temp_max_c: float,
    humidity_pct: float,
    rainfall_mm: float,
    population_multiplier: float = 1.0,
) -> dict:
    ctx = get_city_baseline_context(city_id)
    enc = _load_artifact("energy/encoders.joblib")
    pop = float(ctx["latest_gr"].get("population", 10_000_000)) * population_multiplier
    lag1 = float(ctx["latest_en"].get("electricity_demand_mw", ctx["en_roll7"])) * population_multiplier
    roll7 = float(ctx["en_roll7"]) * population_multiplier
    cdd = max(0.0, float(temp_mean_c) - 23.5)

    row = pd.DataFrame([{
        "city_code": int(enc["city_encoder"].transform([city_id])[0]),
        "season_code": int(enc["season_encoder"].transform([season])[0]),
        "month": int(month),
        "day_of_week": 6 if is_weekend else 2,
        "is_weekend": int(is_weekend),
        "population": pop,
        "temperature_mean_c": float(temp_mean_c),
        "temperature_max_c": float(temp_max_c),
        "cooling_degree_days": cdd,
        "humidity_pct": float(humidity_pct),
        "rainfall_mm": float(rainfall_mm),
        "elec_lag1": lag1,
        "elec_roll7": roll7,
    }])
    mdl = _load_artifact("energy/best_electricity_demand.joblib")
    pred_mw = max(200.0, float(mdl.predict(row)[0]))
    return {
        "predicted_electricity_mw": round(pred_mw, 1),
        "predicted_electricity_mwh": round(pred_mw * 24.0, 1),
        "cooling_degree_days": round(cdd, 2),
    }


def predict_urban_growth(city_id: str, target_year: int = 2030) -> dict:
    """Forecast city agglomeration population and built-up area for a future year."""
    gr_df = _load_df(str(PROCESSED_DATA_DIR / "city_urban_growth.parquet"))
    c_gr = gr_df[gr_df["city_id"] == city_id].sort_values("year")
    latest = c_gr.iloc[-1]
    city_enc = _load_artifact("population/city_encoder.joblib")
    city_code = int(city_enc.transform([city_id])[0])

    # Project macro urban % smoothly (~+0.45%/yr) & GDP per capita (~+5.5%/yr) from latest anchor
    yrs_ahead = max(0, int(target_year) - int(latest["year"]))
    urb_pct = float(latest["india_urban_pct"]) + 0.45 * yrs_ahead
    gdp_pc = float(latest["india_gdp_per_capita_usd"]) * (1.055 ** yrs_ahead)

    row = pd.DataFrame([{
        "city_code": city_code,
        "year": int(target_year),
        "city_area_km2": float(CITIES[city_id]["area_sq_km"]),
        "india_urban_pct": urb_pct,
        "india_gdp_per_capita_usd": gdp_pc,
    }])
    m_pop = _load_artifact("population/best_population_growth.joblib")
    m_bu = _load_artifact("population/best_builtup_growth.joblib")

    # Tree models plateau past training max year, so blend ML tree estimate with city CAGR when extrapolating past 2025
    base_pop_2025 = float(latest["population"])
    pop_2015 = float(c_gr[c_gr["year"] == 2015]["population"].iloc[0]) if not c_gr[c_gr["year"] == 2015].empty else base_pop_2025 * 0.8
    cagr = (base_pop_2025 / max(pop_2015, 1.0)) ** (1.0 / 10.0) - 1.0
    ml_pop = float(m_pop.predict(row)[0])
    proj_pop = round(max(ml_pop, base_pop_2025 * ((1.0 + cagr) ** yrs_ahead)))

    base_bu_2025 = float(latest["built_up_area_km2"])
    bu_2015 = float(c_gr[c_gr["year"] == 2015]["built_up_area_km2"].iloc[0]) if not c_gr[c_gr["year"] == 2015].empty else base_bu_2025 * 0.8
    bu_rate = (base_bu_2025 - bu_2015) / 10.0
    ml_bu = float(m_bu.predict(row)[0])
    proj_bu = min(float(CITIES[city_id]["area_sq_km"]) * 0.98, round(max(ml_bu, base_bu_2025 + bu_rate * yrs_ahead), 1))

    return {
        "year": int(target_year),
        "projected_population": int(proj_pop),
        "projected_built_up_km2": proj_bu,
        "projected_density_per_km2": round(proj_pop / max(float(CITIES[city_id]["area_sq_km"]), 1.0), 1),
        "cpheeo_water_norm_mld": round(proj_pop * 0.000135, 1),
    }


def forecast_7_days(city_id: str) -> dict:
    """Combine live Open-Meteo 7-day weather forecast with trained ML models for 7-day multi-domain outlook."""
    cached = _FORECAST_CACHE.get(city_id)
    if cached and (time.time() - cached[0]) < 900:
        return cached[1]
    try:
        live = fetch_live_forecast(city_id, days=7)
        daily_wx = live.get("weather", {})
        dates = daily_wx.get("time", [])
    except Exception:
        dates = []
        daily_wx = {}

    if not dates:
        # Fallback to latest seasonal weather profile if offline
        ctx = get_city_baseline_context(city_id)
        lwx = ctx["latest_wx"]
        base_dt = datetime.now().date()
        dates = [(base_dt + timedelta(days=i)).isoformat() for i in range(7)]
        tmax = [float(lwx.get("temperature_2m_max", 31.0))] * 7
        tmin = [float(lwx.get("temperature_2m_min", 21.0))] * 7
        rain = [float(lwx.get("precipitation_sum", 1.0))] * 7
        wind = [float(lwx.get("wind_speed_10m_max", 12.0))] * 7
        hum = [float(lwx.get("relative_humidity_2m_mean", 60.0))] * 7
    else:
        tmax = daily_wx.get("temperature_2m_max", [31.0] * 7)
        tmin = daily_wx.get("temperature_2m_min", [21.0] * 7)
        rain = daily_wx.get("precipitation_sum", [0.0] * 7)
        wind = daily_wx.get("wind_speed_10m_max", [12.0] * 7)
        hum = daily_wx.get("relative_humidity_2m_mean", [60.0] * 7)

    ctx = get_city_baseline_context(city_id)
    zone_id = ctx["zone_id"]
    laq = ctx["latest_aq"]
    pm25_seed = float(laq.get("pm2_5", 42.0))
    pm10_seed = float(laq.get("pm10", 78.0))
    no2_seed = float(laq.get("no2", 28.0))

    forecast_rows = []
    for i, d_str in enumerate(dates[:7]):
        dt = datetime.fromisoformat(d_str)
        t_max = float(tmax[i] or 31.0)
        t_min = float(tmin[i] or 21.0)
        t_mean = 0.5 * (t_max + t_min)
        r_mm = float(rain[i] or 0.0)
        w_kmh = float(wind[i] or 12.0)
        h_pct = float(hum[i] or 60.0)
        m = dt.month
        season = "Winter" if m in (12, 1, 2) else ("Summer" if m in (3, 4, 5) else ("Monsoon" if m in (6, 7, 8, 9) else "Post-Monsoon"))

        aq_p = predict_air_quality(city_id, zone_id, pm25_seed, pm10_seed, no2_seed, t_mean, h_pct, r_mm, w_kmh)
        pm25_seed = aq_p["predicted_pm25"]
        pm10_seed = aq_p["predicted_pm10"]

        tr_p = predict_traffic(city_id, zone_id, 18, dt.weekday(), 0, t_mean, r_mm)
        wt_p = predict_water_demand(city_id, m, season, t_mean, t_max, h_pct, r_mm)
        en_p = predict_electricity_demand(city_id, m, season, int(dt.weekday() >= 5), t_mean, t_max, h_pct, r_mm)

        forecast_rows.append({
            "date": d_str,
            "temp_mean_c": round(t_mean, 1),
            "rain_mm": round(r_mm, 1),
            "predicted_pm25": aq_p["predicted_pm25"],
            "predicted_aqi": aq_p["predicted_indian_aqi"],
            "aqi_category": aq_p["predicted_category"],
            "peak_traffic_volume": tr_p["predicted_traffic_volume"],
            "peak_congestion": tr_p["predicted_congestion"],
            "water_demand_mld": wt_p["predicted_water_demand_mld"],
            "electricity_mw": en_p["predicted_electricity_mw"],
        })

    res = {"city_id": city_id, "zone_id": zone_id, "forecast": forecast_rows}
    _FORECAST_CACHE[city_id] = (time.time(), res)
    return res
