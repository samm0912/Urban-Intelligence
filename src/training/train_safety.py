"""Road Accident Risk Intelligence ML Pipeline.

Trains and evaluates:
- Logistic Regression (Baseline)
- Random Forest Classifier (balanced class weighting on training fold)
- XGBoost Classifier
Note: Predicts modeled risk strictly from physical road, lighting, weather, and temporal factors
(never leaks historical accident count or risk score into features).
"""

from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from config import DEMO_DATA_DIR, MODELS_DIR
from src.evaluation.metrics import compute_shap_summary, evaluate_classification

ACCIDENT_MODEL_DIR = MODELS_DIR / "accident"
ACCIDENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

RISK_CLASSES = ["Low", "Moderate", "High"]


def train_safety_models() -> dict:
    df = pd.read_parquet(DEMO_DATA_DIR / "road_accidents_demo.parquet")

    encoders = {}
    for col in ["city_id", "road_type", "lighting_condition", "weather_condition"]:
        le = LabelEncoder()
        df[f"{col}_code"] = le.fit_transform(df[col])
        encoders[col] = le
    joblib.dump(encoders, ACCIDENT_MODEL_DIR / "encoders.joblib")

    feature_cols = [
        "city_id_code", "road_type_code", "lighting_condition_code", "weather_condition_code",
        "lanes", "speed_limit_kmh", "junction_density", "hour", "is_peak_hour", "lat", "lon",
    ]
    risk_map = {lbl: idx for idx, lbl in enumerate(RISK_CLASSES)}
    X = df[feature_cols]
    y = df["accident_risk_class"].map(risk_map).values

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.22, random_state=42, stratify=y)

    # 1. Logistic Regression Baseline
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)

    # 2. Random Forest Classifier
    rf_clf = RandomForestClassifier(n_estimators=80, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=1)
    rf_clf.fit(X_train, y_train)

    # 3. XGBoost Classifier
    xgb_clf = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.07, random_state=42, n_jobs=1, verbosity=0)
    xgb_clf.fit(X_train, y_train)

    candidates = {
        "LogisticRegressionBaseline": lr_pipe,
        "RandomForestClassifier": rf_clf,
        "XGBoostClassifier": xgb_clf,
    }

    evals = {}
    for name, mdl in candidates.items():
        pred = mdl.predict(X_test)
        prob = mdl.predict_proba(X_test)
        m = evaluate_classification(y_test, pred, prob, labels=[0, 1, 2])
        m["class_names"] = RISK_CLASSES
        evals[name] = m

    best_name = max(evals.keys(), key=lambda k: evals[k]["f1_score"])
    best_model = candidates[best_name]
    joblib.dump(best_model, ACCIDENT_MODEL_DIR / "best_accident_risk.joblib")

    fi = []
    if hasattr(best_model, "feature_importances_"):
        fi = sorted(
            [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(feature_cols, best_model.feature_importances_)],
            key=lambda x: x["importance"],
            reverse=True,
        )
    shap_vals = compute_shap_summary(best_model, X_test, feature_cols) if best_name != "LogisticRegressionBaseline" else []

    return {
        "module": "road_safety",
        "provenance": "CALIBRATED_BENCHMARK_DEMO (anchored to real OSM road segments)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "targets": {
            "accident_risk_class": {
                "task_type": "classification",
                "best_model": best_name,
                "algorithms": evals,
                "best_metrics": evals[best_name],
                "feature_importance": fi,
                "shap_summary": shap_vals,
            }
        },
    }
