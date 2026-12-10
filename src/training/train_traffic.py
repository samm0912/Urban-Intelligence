"""Traffic Volume & Congestion ML Pipeline (Calibrated Benchmark anchored to real weather & OSM road density).

Trains and evaluates:
1. Traffic Volume Regression (Linear Regression baseline, Random Forest, Gradient Boosting, XGBoost)
2. Congestion Level Classification: Low / Moderate / High / Severe (Random Forest, Gradient Boosting, XGBoost)
3. Isolation Forest Traffic Anomaly Detection
"""

from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

from config import DEMO_DATA_DIR, MODELS_DIR
from src.evaluation.metrics import (
    compute_shap_summary,
    evaluate_classification,
    evaluate_regression,
)

TRAFFIC_MODEL_DIR = MODELS_DIR / "traffic"
TRAFFIC_MODEL_DIR.mkdir(parents=True, exist_ok=True)

CONGESTION_ORDER = ["Low", "Moderate", "High", "Severe"]


def train_traffic_models() -> dict:
    df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["city_id", "zone_id", "date", "hour"]).reset_index(drop=True)

    # Lagged traffic volume at same zone & hour slot (previous day) -> strictly past information!
    df["vol_prev_day_same_hr"] = df.groupby(["city_id", "zone_id", "hour"])["traffic_volume"].shift(1)
    df["vol_roll7_same_hr"] = df.groupby(["city_id", "zone_id", "hour"])["traffic_volume"].transform(
        lambda s: s.shift(1).rolling(7).mean()
    )

    city_enc = LabelEncoder()
    zone_enc = LabelEncoder()
    ztype_enc = LabelEncoder()
    df["city_code"] = city_enc.fit_transform(df["city_id"])
    df["zone_code"] = zone_enc.fit_transform(df["zone_id"])
    df["zone_type_code"] = ztype_enc.fit_transform(df["zone_type"])
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    joblib.dump(
        {"city_encoder": city_enc, "zone_encoder": zone_enc, "ztype_encoder": ztype_enc},
        TRAFFIC_MODEL_DIR / "encoders.joblib",
    )

    feature_cols = [
        "city_code", "zone_code", "zone_type_code", "lat", "lon",
        "hour", "sin_hour", "cos_hour", "day_of_week", "month",
        "is_weekend", "is_holiday",
        "temperature_c", "precipitation_mm",
        "nearby_major_roads", "avg_road_lanes", "road_capacity",
        "vol_prev_day_same_hr", "vol_roll7_same_hr",
    ]
    df = df.dropna(subset=feature_cols + ["traffic_volume", "congestion_level"]).reset_index(drop=True)

    # Temporal split (last 20% of dates held out)
    unique_dates = np.sort(df["date"].unique())
    split_date = unique_dates[int(len(unique_dates) * 0.80)]
    train_mask = df["date"] <= split_date
    test_mask = df["date"] > split_date

    X_train, X_test = df.loc[train_mask, feature_cols], df.loc[test_mask, feature_cols]
    y_train_reg = df.loc[train_mask, "traffic_volume"].values
    y_test_reg = df.loc[test_mask, "traffic_volume"].values

    results = {
        "module": "traffic",
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real ERA5 weather & OSM road topology)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split_date": str(pd.to_datetime(split_date).date()),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "targets": {},
    }

    # Regression models
    ridge = Ridge(alpha=1.0).fit(X_train, y_train_reg)
    rf_reg = RandomForestRegressor(n_estimators=40, max_depth=9, max_samples=0.35, min_samples_leaf=6, random_state=42, n_jobs=1).fit(X_train, y_train_reg)
    gb_reg = HistGradientBoostingRegressor(max_iter=90, max_depth=6, learning_rate=0.08, random_state=42).fit(X_train, y_train_reg)
    xgb_reg = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.07, random_state=42, n_jobs=1, verbosity=0).fit(X_train, y_train_reg)

    reg_candidates = {
        "RidgeBaseline": ridge,
        "RandomForestRegressor": rf_reg,
        "HistGradientBoostingRegressor": gb_reg,
        "XGBoostRegressor": xgb_reg,
    }
    reg_evals = {}
    reg_preds = {}
    for name, mdl in reg_candidates.items():
        pred = mdl.predict(X_test)
        reg_evals[name] = evaluate_regression(y_test_reg, pred)
        reg_preds[name] = pred

    best_reg_name = min(reg_evals.keys(), key=lambda k: reg_evals[k]["rmse"])
    best_reg = reg_candidates[best_reg_name]
    joblib.dump(best_reg, TRAFFIC_MODEL_DIR / "best_traffic_volume.joblib")

    fi = []
    if hasattr(best_reg, "feature_importances_"):
        fi = sorted(
            [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(feature_cols, best_reg.feature_importances_)],
            key=lambda x: x["importance"],
            reverse=True,
        )[:12]
    shap_vals = compute_shap_summary(best_reg, X_test, feature_cols) if best_reg_name != "RidgeBaseline" else []

    sample_df = df.loc[test_mask, ["city_id", "zone_id", "date", "hour"]].copy()
    sample_df["actual"] = np.round(y_test_reg, 1)
    sample_df["predicted"] = np.round(reg_preds[best_reg_name], 1)
    sample_records = sample_df.tail(250).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")

    results["targets"]["traffic_volume"] = {
        "task_type": "regression",
        "best_model": best_reg_name,
        "algorithms": reg_evals,
        "best_metrics": reg_evals[best_reg_name],
        "feature_importance": fi,
        "shap_summary": shap_vals,
        "actual_vs_predicted_sample": sample_records,
    }

    # Congestion Classification
    cong_map = {lbl: idx for idx, lbl in enumerate(CONGESTION_ORDER)}
    y_train_clf = df.loc[train_mask, "congestion_level"].map(cong_map).values
    y_test_clf = df.loc[test_mask, "congestion_level"].map(cong_map).values

    rf_clf = RandomForestClassifier(n_estimators=40, max_depth=9, max_samples=0.35, class_weight="balanced", random_state=42, n_jobs=1).fit(X_train, y_train_clf)
    gb_clf = HistGradientBoostingClassifier(max_iter=90, max_depth=6, learning_rate=0.08, random_state=42).fit(X_train, y_train_clf)
    xgb_clf = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.07, random_state=42, n_jobs=1, verbosity=0).fit(X_train, y_train_clf)

    clf_candidates = {
        "RandomForestClassifier": rf_clf,
        "HistGradientBoostingClassifier": gb_clf,
        "XGBoostClassifier": xgb_clf,
    }
    clf_evals = {}
    for name, mdl in clf_candidates.items():
        pred = mdl.predict(X_test)
        prob = mdl.predict_proba(X_test)
        m = evaluate_classification(y_test_clf, pred, prob, labels=[0, 1, 2, 3])
        m["class_names"] = CONGESTION_ORDER
        clf_evals[name] = m

    best_clf_name = max(clf_evals.keys(), key=lambda k: clf_evals[k]["f1_score"])
    joblib.dump(clf_candidates[best_clf_name], TRAFFIC_MODEL_DIR / "best_congestion_classifier.joblib")

    results["targets"]["congestion_level"] = {
        "task_type": "classification",
        "best_model": best_clf_name,
        "algorithms": clf_evals,
        "best_metrics": clf_evals[best_clf_name],
    }

    # Traffic Anomaly Detection
    iso = IsolationForest(contamination=0.02, random_state=42, n_jobs=1)
    anom_cols = ["traffic_volume", "vc_ratio", "hour", "precipitation_mm"]
    df["anomaly_flag"] = iso.fit_predict(df[anom_cols])
    df["anomaly_score"] = -iso.decision_function(df[anom_cols])
    joblib.dump(iso, TRAFFIC_MODEL_DIR / "traffic_isolation_forest.joblib")

    anom_df = df[df["anomaly_flag"] == -1].sort_values("anomaly_score", ascending=False).head(300).copy()
    anom_df["date"] = anom_df["date"].dt.strftime("%Y-%m-%d")
    anom_df.to_parquet(DEMO_DATA_DIR / "traffic_anomalies_demo.parquet", index=False)

    results["anomaly_detection"] = {
        "algorithm": "IsolationForest",
        "total_records": int(len(df)),
        "anomalies_detected": int((df["anomaly_flag"] == -1).sum()),
        "anomaly_pct": round(100.0 * float((df["anomaly_flag"] == -1).mean()), 2),
    }
    return results
