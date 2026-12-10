"""Phase 3 ML Training Orchestrator: runs all 7 independent ML pipelines & saves model_registry.json."""

import json
from datetime import datetime, timezone

from config import ARTIFACTS_DIR
from src.training.train_air_quality import train_air_quality_models
from src.training.train_traffic import train_traffic_models
from src.training.train_safety import train_safety_models
from src.training.train_utilities import (
    train_energy_models,
    train_urban_growth_and_accessibility,
    train_water_models,
)


def run_all_training() -> dict:
    registry = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "modules": {},
    }

    print("[ML 1/6] Training Air Quality (PM2.5, PM10, Indian AQI, Category, IsolationForest)...")
    registry["modules"]["air_quality"] = train_air_quality_models()

    print("[ML 2/6] Training Traffic Volume & Congestion Classification...")
    registry["modules"]["traffic"] = train_traffic_models()

    print("[ML 3/6] Training Road Accident Risk Intelligence...")
    registry["modules"]["road_safety"] = train_safety_models()

    print("[ML 4/6] Training Smart Water Demand & Anomaly Detection...")
    registry["modules"]["water"] = train_water_models()

    print("[ML 5/6] Training Electricity Consumption & Anomaly Detection...")
    registry["modules"]["energy"] = train_energy_models()

    print("[ML 6/6] Training Urban Growth & Accessibility KMeans Clustering...")
    ug_acc = train_urban_growth_and_accessibility()
    registry["modules"]["urban_growth"] = ug_acc["urban_growth"]
    registry["modules"]["accessibility_clustering"] = ug_acc["accessibility_clustering"]

    out_path = ARTIFACTS_DIR / "model_registry.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    print(f"[DONE] All ML models trained and registered in {out_path}")
    return registry


if __name__ == "__main__":
    run_all_training()
