"""Water Demand, Electricity Demand, Urban Growth & Accessibility Clustering ML Pipelines."""

from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBRegressor

from config import DEMO_DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from src.evaluation.metrics import (
    compute_shap_summary,
    evaluate_clustering,
    evaluate_regression,
)

for _sub in ["water", "energy", "population"]:
    (MODELS_DIR / _sub).mkdir(parents=True, exist_ok=True)


def _train_utility_regressor(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    model_dir,
    model_filename: str,
    anom_features: list[str],
    anom_out_path,
) -> dict:
    df = df.sort_values(["city_id", "date"]).reset_index(drop=True)
    unique_dates = np.sort(df["date"].unique())
    split_date = unique_dates[int(len(unique_dates) * 0.80)]
    train_mask = df["date"] <= split_date
    test_mask = df["date"] > split_date

    X_train, X_test = df.loc[train_mask, feature_cols], df.loc[test_mask, feature_cols]
    y_train, y_test = df.loc[train_mask, target_col].values, df.loc[test_mask, target_col].values

    lr = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=70, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=1).fit(X_train, y_train)
    xgb = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.06, random_state=42, n_jobs=1, verbosity=0).fit(X_train, y_train)

    candidates = {"LinearRegressionBaseline": lr, "RandomForestRegressor": rf, "XGBoostRegressor": xgb}
    evals, preds = {}, {}
    for name, mdl in candidates.items():
        p = mdl.predict(X_test)
        evals[name] = evaluate_regression(y_test, p)
        preds[name] = p

    best_name = min(evals.keys(), key=lambda k: evals[k]["rmse"])
    best_model = candidates[best_name]
    joblib.dump(best_model, model_dir / model_filename)

    fi = []
    if hasattr(best_model, "feature_importances_"):
        fi = sorted(
            [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(feature_cols, best_model.feature_importances_)],
            key=lambda x: x["importance"],
            reverse=True,
        )
    shap_vals = compute_shap_summary(best_model, X_test, feature_cols) if best_name != "LinearRegressionBaseline" else []

    sample_df = df.loc[test_mask, ["city_id", "date"]].copy()
    sample_df["actual"] = np.round(y_test, 1)
    sample_df["predicted"] = np.round(preds[best_name], 1)
    sample_records = sample_df.tail(200).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")

    # Isolation Forest Anomaly Detection (trained on residual + key drivers per city)
    df["model_pred_full"] = best_model.predict(df[feature_cols])
    df["residual_pct"] = (df[target_col] - df["model_pred_full"]) / np.maximum(df["model_pred_full"], 1.0)
    iso = IsolationForest(contamination=0.025, random_state=42, n_jobs=1)
    iso_feats = anom_features + ["residual_pct"]
    df["anomaly_flag"] = iso.fit_predict(df[iso_feats])
    df["anomaly_score"] = -iso.decision_function(df[iso_feats])
    joblib.dump(iso, model_dir / f"{model_filename.replace('.joblib', '')}_iso.joblib")

    y_anom_true = df["known_anomaly_event"].values
    y_anom_pred = (df["anomaly_flag"] == -1).astype(int).values
    anom_precision = round(float(precision_score(y_anom_true, y_anom_pred, zero_division=0)), 4)
    anom_recall = round(float(recall_score(y_anom_true, y_anom_pred, zero_division=0)), 4)
    anom_f1 = round(float(f1_score(y_anom_true, y_anom_pred, zero_division=0)), 4)

    anom_df = df[df["anomaly_flag"] == -1].sort_values("anomaly_score", ascending=False).head(250).copy()
    anom_df["date"] = anom_df["date"].dt.strftime("%Y-%m-%d")
    anom_df.to_parquet(anom_out_path, index=False)

    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split_date": str(pd.to_datetime(split_date).date()),
        "best_model": best_name,
        "algorithms": evals,
        "best_metrics": evals[best_name],
        "feature_importance": fi,
        "shap_summary": shap_vals,
        "actual_vs_predicted_sample": sample_records,
        "anomaly_detection": {
            "algorithm": "IsolationForest (Residual + Driver Vector)",
            "total_records": int(len(df)),
            "anomalies_detected": int(y_anom_pred.sum()),
            "anomaly_pct": round(100.0 * float(y_anom_pred.mean()), 2),
            "validation_against_known_events": {
                "precision": anom_precision,
                "recall": anom_recall,
                "f1_score": anom_f1,
            },
        },
    }


def train_water_models() -> dict:
    df = pd.read_parquet(DEMO_DATA_DIR / "water_demand_daily_demo.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["city_id", "date"]).reset_index(drop=True)
    df["water_lag1"] = df.groupby("city_id")["water_demand_mld"].shift(1)
    df["water_roll7"] = df.groupby("city_id")["water_demand_mld"].transform(lambda s: s.shift(1).rolling(7).mean())

    city_enc = LabelEncoder()
    season_enc = LabelEncoder()
    df["city_code"] = city_enc.fit_transform(df["city_id"])
    df["season_code"] = season_enc.fit_transform(df["season"])
    joblib.dump({"city_encoder": city_enc, "season_encoder": season_enc}, MODELS_DIR / "water" / "encoders.joblib")

    feature_cols = [
        "city_code", "season_code", "month", "day_of_week",
        "population", "temperature_mean_c", "temperature_max_c",
        "humidity_pct", "rainfall_mm", "water_lag1", "water_roll7",
    ]
    df = df.dropna(subset=feature_cols + ["water_demand_mld"]).reset_index(drop=True)

    res = _train_utility_regressor(
        df=df,
        target_col="water_demand_mld",
        feature_cols=feature_cols,
        model_dir=MODELS_DIR / "water",
        model_filename="best_water_demand.joblib",
        anom_features=["water_demand_mld", "temperature_mean_c", "rainfall_mm"],
        anom_out_path=DEMO_DATA_DIR / "water_anomalies_demo.parquet",
    )
    return {
        "module": "water",
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real ERA5 weather & city population)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "targets": {"water_demand_mld": {**res, "task_type": "regression"}},
        "anomaly_detection": res["anomaly_detection"],
    }


def train_energy_models() -> dict:
    df = pd.read_parquet(DEMO_DATA_DIR / "electricity_demand_daily_demo.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["city_id", "date"]).reset_index(drop=True)
    df["elec_lag1"] = df.groupby("city_id")["electricity_demand_mw"].shift(1)
    df["elec_roll7"] = df.groupby("city_id")["electricity_demand_mw"].transform(lambda s: s.shift(1).rolling(7).mean())

    city_enc = LabelEncoder()
    season_enc = LabelEncoder()
    df["city_code"] = city_enc.fit_transform(df["city_id"])
    df["season_code"] = season_enc.fit_transform(df["season"])
    joblib.dump({"city_encoder": city_enc, "season_encoder": season_enc}, MODELS_DIR / "energy" / "encoders.joblib")

    feature_cols = [
        "city_code", "season_code", "month", "day_of_week", "is_weekend",
        "population", "temperature_mean_c", "temperature_max_c",
        "cooling_degree_days", "humidity_pct", "rainfall_mm",
        "elec_lag1", "elec_roll7",
    ]
    df = df.dropna(subset=feature_cols + ["electricity_demand_mw"]).reset_index(drop=True)

    res = _train_utility_regressor(
        df=df,
        target_col="electricity_demand_mw",
        feature_cols=feature_cols,
        model_dir=MODELS_DIR / "energy",
        model_filename="best_electricity_demand.joblib",
        anom_features=["electricity_demand_mw", "cooling_degree_days", "temperature_max_c"],
        anom_out_path=DEMO_DATA_DIR / "energy_anomalies_demo.parquet",
    )
    return {
        "module": "energy",
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real ERA5 weather & city population)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "targets": {"electricity_demand_mw": {**res, "task_type": "regression"}},
        "anomaly_detection": res["anomaly_detection"],
    }


def train_urban_growth_and_accessibility() -> dict:
    # 1. Urban Growth Population & Built-Up Expansion
    gdf = pd.read_parquet(PROCESSED_DATA_DIR / "city_urban_growth.parquet").sort_values(["city_id", "year"]).reset_index(drop=True)
    city_enc = LabelEncoder()
    gdf["city_code"] = city_enc.fit_transform(gdf["city_id"])
    joblib.dump(city_enc, MODELS_DIR / "population" / "city_encoder.joblib")

    feature_cols = ["city_code", "year", "city_area_km2", "india_urban_pct", "india_gdp_per_capita_usd"]
    train_mask = gdf["year"] <= 2018
    test_mask = gdf["year"] > 2018

    X_train, X_test = gdf.loc[train_mask, feature_cols], gdf.loc[test_mask, feature_cols]
    y_train_pop, y_test_pop = gdf.loc[train_mask, "population"].values, gdf.loc[test_mask, "population"].values

    lr_p = LinearRegression().fit(X_train, y_train_pop)
    rf_p = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42).fit(X_train, y_train_pop)
    xgb_p = XGBRegressor(n_estimators=140, max_depth=4, learning_rate=0.07, random_state=42, verbosity=0).fit(X_train, y_train_pop)

    pop_evals = {
        "LinearRegression": evaluate_regression(y_test_pop, lr_p.predict(X_test)),
        "RandomForestRegressor": evaluate_regression(y_test_pop, rf_p.predict(X_test)),
        "XGBoostRegressor": evaluate_regression(y_test_pop, xgb_p.predict(X_test)),
    }
    best_pop_name = min(pop_evals.keys(), key=lambda k: pop_evals[k]["rmse"])
    best_pop = {"LinearRegression": lr_p, "RandomForestRegressor": rf_p, "XGBoostRegressor": xgb_p}[best_pop_name]
    joblib.dump(best_pop, MODELS_DIR / "population" / "best_population_growth.joblib")

    # Built-up area model
    y_train_bu, y_test_bu = gdf.loc[train_mask, "built_up_area_km2"].values, gdf.loc[test_mask, "built_up_area_km2"].values
    lr_bu = LinearRegression().fit(X_train, y_train_bu)
    rf_bu = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42).fit(X_train, y_train_bu)
    xgb_bu = XGBRegressor(n_estimators=140, max_depth=4, learning_rate=0.07, random_state=42, verbosity=0).fit(X_train, y_train_bu)
    bu_evals = {
        "LinearRegression": evaluate_regression(y_test_bu, lr_bu.predict(X_test)),
        "RandomForestRegressor": evaluate_regression(y_test_bu, rf_bu.predict(X_test)),
        "XGBoostRegressor": evaluate_regression(y_test_bu, xgb_bu.predict(X_test)),
    }
    best_bu_name = min(bu_evals.keys(), key=lambda k: bu_evals[k]["rmse"])
    best_bu = {"LinearRegression": lr_bu, "RandomForestRegressor": rf_bu, "XGBoostRegressor": xgb_bu}[best_bu_name]
    joblib.dump(best_bu, MODELS_DIR / "population" / "best_builtup_growth.joblib")

    # 2. Geospatial Accessibility Clustering (KMeans k=3 on REAL OSM Zone Accessibility)
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    cluster_cols = [
        "hospital_access_score", "school_access_score", "transit_access_score",
        "park_access_score", "market_access_score", "emergency_access_score",
    ]
    scaler = StandardScaler()
    X_cl = scaler.fit_transform(acc_df[cluster_cols].values)
    kmeans = KMeans(n_clusters=3, n_init=20, random_state=42)
    labels = kmeans.fit_predict(X_cl)
    cl_metrics = evaluate_clustering(X_cl, labels)

    # Order cluster IDs by mean overall accessibility score so labels are semantic & consistent
    acc_df["raw_cluster"] = labels
    cluster_means = acc_df.groupby("raw_cluster")["overall_accessibility_score"].mean().sort_values()
    rank_names = {}
    ordered_ids = list(cluster_means.index)
    name_map = ["Underserved Priority Zone", "Moderate Transition Zone", "High Accessibility Core"]
    for idx, cid in enumerate(ordered_ids):
        rank_names[cid] = name_map[idx]
    acc_df["accessibility_cluster"] = acc_df["raw_cluster"].map(rank_names)
    acc_df.drop(columns=["raw_cluster"], inplace=True)
    acc_df.to_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet", index=False)
    acc_df.to_csv(PROCESSED_DATA_DIR / "zone_accessibility.csv", index=False)

    joblib.dump({"scaler": scaler, "kmeans": kmeans, "cluster_names": rank_names}, MODELS_DIR / "population" / "accessibility_kmeans.joblib")

    return {
        "urban_growth": {
            "module": "urban_growth",
            "provenance": "REAL_REFERENCE_SERIES (Census of India + UN WUP + World Bank API)",
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "targets": {
                "city_population": {"task_type": "regression", "best_model": best_pop_name, "algorithms": pop_evals, "best_metrics": pop_evals[best_pop_name]},
                "built_up_area_km2": {"task_type": "regression", "best_model": best_bu_name, "algorithms": bu_evals, "best_metrics": bu_evals[best_bu_name]},
            },
        },
        "accessibility_clustering": {
            "module": "accessibility_clustering",
            "provenance": "REAL_API (OpenStreetMap Overpass POIs)",
            "algorithm": "KMeans (k=3)",
            "zones_clustered": int(len(acc_df)),
            "metrics": cl_metrics,
        },
    }
