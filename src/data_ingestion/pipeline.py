"""End-to-end Phase 2 ingestion pipeline orchestrator & EDA summary generator."""

import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from config import PROCESSED_DATA_DIR, DEMO_DATA_DIR
from src.data_ingestion.weather_air_quality import ingest_all_weather_and_air_quality
from src.data_ingestion.osm_infrastructure import ingest_all_osm_infrastructure
from src.data_ingestion.world_bank_growth import ingest_urban_growth_data
from src.data_ingestion.opencity_india import discover_and_download_opencity, download_ward_geojsons
from src.data_ingestion.calibrated_benchmark import build_calibrated_benchmarks
from src.data_ingestion.data_dictionary import get_data_dictionary


def run_full_ingestion() -> dict:
    """Execute all real-world and calibrated-benchmark ingestion steps with EDA report."""
    summary = {"run_timestamp_utc": datetime.now(timezone.utc).isoformat(), "datasets": {}}

    print("[1/5] Ingesting Open-Meteo real weather & sub-city air quality...")
    wx_aq = ingest_all_weather_and_air_quality()
    summary["datasets"]["weather_daily"] = {
        "rows": len(wx_aq["weather"]),
        "cities": wx_aq["weather"]["city_id"].nunique() if not wx_aq["weather"].empty else 0,
        "provenance": "REAL_API",
    }
    summary["datasets"]["air_quality_zone_daily"] = {
        "rows": len(wx_aq["air_quality"]),
        "zones": wx_aq["air_quality"]["zone_id"].nunique() if not wx_aq["air_quality"].empty else 0,
        "provenance": "REAL_API",
    }

    print("[2/5] Ingesting OpenStreetMap Overpass POIs & arterial road networks...")
    osm = ingest_all_osm_infrastructure()
    summary["datasets"]["osm_pois"] = {"rows": len(osm["pois"]), "provenance": "REAL_API"}
    summary["datasets"]["osm_roads"] = {"rows": len(osm["roads"]), "provenance": "REAL_API"}
    summary["datasets"]["zone_accessibility"] = {"rows": len(osm["zone_accessibility"]), "provenance": "REAL_API"}

    print("[3/5] Ingesting World Bank India macro indicators & city population growth...")
    ug = ingest_urban_growth_data()
    summary["datasets"]["world_bank_india"] = {"rows": len(ug["world_bank"]), "provenance": "REAL_API"}
    summary["datasets"]["city_urban_growth"] = {"rows": len(ug["city_growth"]), "provenance": "REAL_REFERENCE_SERIES"}

    print("[4/5] Querying OpenCity India & DataMeet municipal ward GeoJSONs...")
    oc = discover_and_download_opencity()
    wards = download_ward_geojsons()
    summary["datasets"]["opencity_catalog"] = oc
    summary["datasets"]["ward_geojsons"] = wards

    print("[5/5] Building weather- & OSM-anchored calibrated benchmarks in data/demo/...")
    bench = build_calibrated_benchmarks()
    for name, df in bench.items():
        summary["datasets"][f"{name}_demo"] = {"rows": len(df), "provenance": "CALIBRATED_BENCHMARK_DEMO"}

    # Generate EDA summary statistics
    eda = _generate_eda_summary()
    summary["eda"] = eda

    with open(PROCESSED_DATA_DIR / "ingestion_manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    with open(PROCESSED_DATA_DIR / "data_dictionary.json", "w", encoding="utf-8") as f:
        json.dump(get_data_dictionary(), f, indent=2)

    print("[DONE] Ingestion & EDA manifest written to data/processed/ingestion_manifest.json")
    return summary


def _generate_eda_summary() -> dict:
    """Compute basic EDA diagnostics (nulls, date spans, distributions) on persisted datasets."""
    eda = {}
    targets = [
        ("weather_daily", PROCESSED_DATA_DIR / "weather_daily.parquet"),
        ("air_quality_zone_daily", PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet"),
        ("zone_accessibility", PROCESSED_DATA_DIR / "zone_accessibility.parquet"),
        ("city_urban_growth", PROCESSED_DATA_DIR / "city_urban_growth.parquet"),
        ("traffic_demo", DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet"),
        ("water_demo", DEMO_DATA_DIR / "water_demand_daily_demo.parquet"),
        ("energy_demo", DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet"),
        ("accidents_demo", DEMO_DATA_DIR / "road_accidents_demo.parquet"),
    ]
    for name, path in targets:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        info = {
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        }
        if "date" in df.columns:
            info["date_min"] = str(pd.to_datetime(df["date"]).min().date())
            info["date_max"] = str(pd.to_datetime(df["date"]).max().date())
        eda[name] = info
    return eda


if __name__ == "__main__":
    run_full_ingestion()
