"""Air Quality ML Pipeline (100% REAL Open-Meteo/CAMS + ERA5 Weather Data).

Trains and evaluates:
1. Next-day PM2.5 regression (Linear Regression baseline, Random Forest, XGBoost)
2. Next-day PM10 regression (Linear Regression baseline, Random Forest, XGBoost)
3. Next-day CPCB Indian AQI regression & AQI category classification
4. Isolation Forest pollution anomaly detection
"""

from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

from config import MODELS_DIR, PROCESSED_DATA_DIR
from src.evaluation.metrics import (
    compute_shap_summary,
    evaluate_classification,
    evaluate_regression,
)


AQ_MODEL_DIR = MODELS_DIR / "air_quality"
AQ_MODEL_DIR.mkdir(parents=True, exist_ok=True)


def _prepare_air_quality_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["city_id", "zone_id", "date"]).reset_index(drop=True)

    # Lagged features (strictly past values to avoid leakage)
    grp = df.groupby(["city_id", "zone_id"])
    df["pm25_lag1"] = grp["pm2_5"].shift(1)
    df["pm25_lag2"] = grp["pm2_5"].shift(2)
    df["pm25_roll3"] = grp["pm2_5"].transform(lambda s: s.shift(1).rolling(3).mean())
    df["pm25_roll7"] = grp["pm2_5"].transform(lambda s: s.shift(1).rolling(7).mean())
    df["pm10_lag1"] = grp["pm10"].shift(1)
    df["pm10_lag2"] = grp["pm10"].shift(2)
    df["pm10_roll3"] = grp["pm10"].transform(lambda s: s.shift(1).rolling(3).mean())
    df["pm10_roll7"] = grp["pm10"].transform(lambda s: s.shift(1).rolling(7).mean())
    df["no2_lag1"] = grp["no2"].shift(1)
    df["o3_lag1"] = grp["o3"].shift(1)
    df["aqi_lag1"] = grp["indian_aqi"].shift(1)
    df["aqi_lag2"] = grp["indian_aqi"].shift(2)
    df["aqi_roll3"] = grp["indian_aqi"].transform(lambda s: s.shift(1).rolling(3).mean())
    df["aqi_roll7"] = grp["indian_aqi"].transform(lambda s: s.shift(1).rolling(7).mean())

    # Next-day targets (explicitly shifted forward -1; features only use <= t)
    df["target_pm25_next"] = grp["pm2_5"].shift(-1)
    df["target_pm10_next"] = grp["pm10"].shift(-1)
    df["target_aqi_next"] = grp["indian_aqi"].shift(-1)
    df["target_cat_next"] = grp["aqi_category"].shift(-1)

    # Calendar cyclical features
    doy = df["date"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.weekday

    city_enc = LabelEncoder()
    df["city_code"] = city_enc.fit_transform(df["city_id"])
    zone_enc = LabelEncoder()
    df["zone_code"] = zone_enc.fit_transform(df["zone_id"])

    joblib.dump({"city_encoder": city_enc, "zone_encoder": zone_enc}, AQ_MODEL_DIR / "encoders.joblib")

    feature_cols = [
        "city_code", "zone_code", "lat", "lon",
        "pm2_5", "pm10", "no2", "so2", "o3", "dust", "indian_aqi",
        "pm25_lag1", "pm25_lag2", "pm25_roll3", "pm25_roll7",
        "pm10_lag1", "pm10_lag2", "pm10_roll3", "pm10_roll7", "no2_lag1", "o3_lag1",
        "aqi_lag1", "aqi_lag2", "aqi_roll3", "aqi_roll7",
        "temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum",
        "wind_speed_10m_max", "surface_pressure_mean",
        "sin_doy", "cos_doy", "month", "day_of_week",
    ]
    df = df.dropna(subset=feature_cols + ["target_pm25_next", "target_pm10_next", "target_aqi_next", "target_cat_next"]).reset_index(drop=True)
    return df, feature_cols


def train_air_quality_models() -> dict:
    """Train PM2.5, PM10, AQI regressors, AQI classifier, and Isolation Forest anomaly detector."""
    path = PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet"
    raw_df = pd.read_parquet(path)
    df, feature_cols = _prepare_air_quality_features(raw_df)

    # Temporal validation split (last 20% of dates held out)
    unique_dates = np.sort(df["date"].unique())
    split_idx = int(len(unique_dates) * 0.80)
    split_date = unique_dates[split_idx]

    train_mask = df["date"] <= split_date
    test_mask = df["date"] > split_date

    X_train, X_test = df.loc[train_mask, feature_cols], df.loc[test_mask, feature_cols]

    results = {
        "module": "air_quality",
        "provenance": "REAL_API (Open-Meteo CAMS + ERA5)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split_date": str(pd.to_datetime(split_date).date()),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "targets": {},
    }

    # Train regression models for PM2.5, PM10, and Indian AQI
    for target_key, target_col in [
        ("pm25_next_day", "target_pm25_next"),
        ("pm10_next_day", "target_pm10_next"),
        ("indian_aqi_next_day", "target_aqi_next"),
    ]:
        y_train = df.loc[train_mask, target_col].values
        y_test = df.loc[test_mask, target_col].values

        # 1. Baseline Linear Regression
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)
        lr_metrics = evaluate_regression(y_test, lr_pred)

        # 2. Random Forest Regressor (fast subsampled ensemble)
        rf = RandomForestRegressor(n_estimators=40, max_depth=9, max_samples=0.4, min_samples_leaf=5, random_state=42, n_jobs=1)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_metrics = evaluate_regression(y_test, rf_pred)

        # 3. XGBoost Regressor
        xgb = XGBRegressor(n_estimators=110, max_depth=5, learning_rate=0.07, random_state=42, n_jobs=1, verbosity=0)
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)
        xgb_metrics = evaluate_regression(y_test, xgb_pred)

        candidates = {
            "LinearRegression": (lr, lr_metrics, lr_pred),
            "RandomForestRegressor": (rf, rf_metrics, rf_pred),
            "XGBoostRegressor": (xgb, xgb_metrics, xgb_pred),
        }
        best_name = min(candidates.keys(), key=lambda k: candidates[k][1]["rmse"])
        best_model, best_metrics, best_pred = candidates[best_name]

        joblib.dump(best_model, AQ_MODEL_DIR / f"best_{target_key}.joblib")

        # Feature importances + SHAP (from tree model for non-linear attribution visibility)
        tree_for_exp = xgb if best_name == "LinearRegression" else best_model
        fi = []
        if hasattr(tree_for_exp, "feature_importances_"):
            fi = sorted(
                [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(feature_cols, tree_for_exp.feature_importances_)],
                key=lambda x: x["importance"],
                reverse=True,
            )[:12]
        shap_vals = compute_shap_summary(tree_for_exp, X_test, feature_cols)

        # Sample actual vs predicted pairs for dashboard visualization
        test_df = df.loc[test_mask, ["city_id", "zone_id", "date"]].copy()
        test_df["actual"] = np.round(y_test, 2)
        test_df["predicted"] = np.round(best_pred, 2)
        sample_records = test_df.tail(250).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")

        results["targets"][target_key] = {
            "task_type": "regression",
            "best_model": best_name,
            "algorithms": {k: v[1] for k, v in candidates.items()},
            "best_metrics": best_metrics,
            "feature_importance": fi,
            "shap_summary": shap_vals,
            "actual_vs_predicted_sample": sample_records,
        }

    # 4. AQI Category Classification (next-day)
    cat_le = LabelEncoder()
    y_cat_all = cat_le.fit_transform(df["target_cat_next"])
    y_cat_train = y_cat_all[train_mask]
    y_cat_test = y_cat_all[test_mask]
    joblib.dump(cat_le, AQ_MODEL_DIR / "aqi_cat_encoder.joblib")

    rf_clf = RandomForestClassifier(n_estimators=40, max_depth=9, max_samples=0.4, class_weight="balanced", random_state=42, n_jobs=1)
    rf_clf.fit(X_train, y_cat_train)
    rf_c_pred = rf_clf.predict(X_test)
    rf_c_prob = rf_clf.predict_proba(X_test)
    rf_c_metrics = evaluate_classification(y_cat_test, rf_c_pred, rf_c_prob, labels=list(range(len(cat_le.classes_))))
    rf_c_metrics["class_names"] = list(cat_le.classes_)

    xgb_clf = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.07, random_state=42, n_jobs=1, verbosity=0)
    xgb_clf.fit(X_train, y_cat_train)
    xgb_c_pred = xgb_clf.predict(X_test)
    xgb_c_prob = xgb_clf.predict_proba(X_test)
    xgb_c_metrics = evaluate_classification(y_cat_test, xgb_c_pred, xgb_c_prob, labels=list(range(len(cat_le.classes_))))
    xgb_c_metrics["class_names"] = list(cat_le.classes_)

    best_clf_name = "XGBoostClassifier" if xgb_c_metrics["f1_score"] >= rf_c_metrics["f1_score"] else "RandomForestClassifier"
    best_clf = xgb_clf if best_clf_name == "XGBoostClassifier" else rf_clf
    joblib.dump(best_clf, AQ_MODEL_DIR / "best_aqi_classifier.joblib")

    results["targets"]["aqi_category_next_day"] = {
        "task_type": "classification",
        "best_model": best_clf_name,
        "algorithms": {"RandomForestClassifier": rf_c_metrics, "XGBoostClassifier": xgb_c_metrics},
        "best_metrics": xgb_c_metrics if best_clf_name == "XGBoostClassifier" else rf_c_metrics,
    }

    # 5. Isolation Forest Anomaly Detector on pollution vectors
    anom_features = ["pm2_5", "pm10", "no2", "so2", "o3", "indian_aqi"]
    iso = IsolationForest(contamination=0.03, random_state=42, n_jobs=1)
    raw_clean = raw_df.dropna(subset=anom_features).copy()
    raw_clean["anomaly_flag"] = iso.fit_predict(raw_clean[anom_features])
    raw_clean["anomaly_score"] = -iso.decision_function(raw_clean[anom_features])
    joblib.dump(iso, AQ_MODEL_DIR / "pollution_isolation_forest.joblib")

    anomalies = raw_clean[raw_clean["anomaly_flag"] == -1].copy()
    anomalies["date"] = pd.to_datetime(anomalies["date"]).dt.strftime("%Y-%m-%d")
    anomalies.sort_values("anomaly_score", ascending=False).head(300).to_parquet(PROCESSED_DATA_DIR / "air_quality_anomalies.parquet", index=False)

    results["anomaly_detection"] = {
        "algorithm": "IsolationForest",
        "total_records": int(len(raw_clean)),
        "anomalies_detected": int(len(anomalies)),
        "anomaly_pct": round(100.0 * len(anomalies) / max(len(raw_clean), 1), 2),
    }
    return results
