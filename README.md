# URBAN INTELLIGENCE – AI-Powered City Brain

**An Intelligent City Prediction, Analysis, Simulation, and Recommendation Platform for Indian Metros**

---

## 1. Project Introduction & Problem Statement

Rapidly urbanizing Indian cities face interconnected pressures across traffic congestion, particulate air pollution, road safety, seasonal water deficits, cooling-driven electricity spikes, and unequal spatial access to healthcare, schools, and green spaces. Traditional smart-city portals display static, siloed charts without cross-domain machine learning, uncertainty transparency, or scenario simulation.

**Urban Intelligence** acts as a unified digital city brain across **6 major Indian metros** (**Bengaluru, Delhi, Mumbai, Pune, Hyderabad, Chennai**) with an extensible configuration architecture for international cities. It integrates real meteorological, atmospheric, geospatial, and macro-urban datasets with 7 independent scikit-learn / XGBoost / Isolation Forest / KMeans ML pipelines, SHAP explainability, an interactive Leaflet Digital Twin, a Future City Simulator, a data-grounded Conversational Assistant, and automated PDF Storyteller reports.

---

## 2. System Architecture

```
+-------------------------------------------------------------------------+
|                    FRONTEND (HTML5 / CSS3 / Vanilla JS)                 |
|  15 Views: City Brain | Digital Twin (Leaflet) | Plotly Analytics       |
|  Live ML Predictors | What-If Simulator | AI Assistant | PDF Reports    |
+------------------------------------+------------------------------------+
                                     | REST JSON APIs (/api/*)
+------------------------------------v------------------------------------+
|                     FLASK BACKEND (app.py + routes/)                    |
|  pages.py | api_core.py | api_domains.py | api_intelligence.py          |
+-------+-------------------------+-------------------------+-------------+
        |                         |                         |
+-------v-------+        +--------v--------+       +--------v--------+
| ML INFERENCE  |        | INTELLIGENCE    |       | REPORTING & AI  |
| predictor.py  |        | city_brain.py   |       | storyteller.py  |
| Cached Joblib |        | engine.py       |       | assistant.py    |
+-------+-------+        +--------+--------+       +--------+--------+
        |                         |                         |
+-------v-------------------------v-------------------------v-------------+
|                 TRAINING & INGESTION PIPELINES (src/)                   |
|  Open-Meteo CAMS/ERA5 | OSM Overpass | World Bank | OpenCity/DataMeet   |
|  data/raw/ -> data/processed/ (REAL) & data/demo/ (BENCHMARK DEMO)      |
+-------------------------------------------------------------------------+
```

---

## 3. Dataset Sources, Geographic Resolution & Provenance

This platform strictly separates real-world datasets (`data/processed/`) from clearly documented calibrated benchmarks (`data/demo/`), and explicitly displays each dataset's geographic resolution:

| Dataset | Source | Provenance | Geographic Resolution |
| :--- | :--- | :--- | :--- |
| **Air Quality & Pollutants** | Open-Meteo Air Quality (Copernicus CAMS) + CPCB NAQI formula | `REAL_API` | Sub-city ~0.1 deg (~11 km grid) across 6 zones/city |
| **Meteorology & Climate** | Open-Meteo Historical Weather (ERA5) + 7-Day Forecast | `REAL_API` | City / ~11-25 km ERA5 grid |
| **Facilities & Arterial Roads** | OpenStreetMap Overpass API | `REAL_API` | Exact WGS84 coordinates within 12 km city radius |
| **India Macro Indicators** | World Bank Open Data API v2 (`api.worldbank.org`) | `REAL_API` | National (India) |
| **Metro Population & Expansion** | Census of India (1991-2011) & UN WUP Agglomeration Series | `REAL_REFERENCE_SERIES` | City / Urban Agglomeration ONLY (never extrapolated to wards) |
| **Municipal Catalog & Wards** | OpenCity India CKAN API & DataMeet Municipal Spatial Data | `REAL_OPEN_DATA` | Municipal Ward GeoJSONs & utility divisions |
| **High-Frequency Traffic, Water, Energy & Road Risk** | Weather- & OSM-anchored Benchmark (`src/data_ingestion/calibrated_benchmark.py`) | `CALIBRATED_BENCHMARK_DEMO` | Zone/City benchmark anchored to real ERA5 weather, OSM road lanes & city populations |

---

## 4. Machine Learning Modules & Algorithms

1. **Air Quality Intelligence (`src/training/train_air_quality.py`)**
   - Predicts next-day **PM2.5**, **PM10**, **CPCB Indian AQI**, and **AQI Category**.
   - Algorithms: Linear Regression (baseline), Random Forest Regressor/Classifier, XGBoost Regressor/Classifier (TimeSeriesSplit CV tuning), Isolation Forest anomaly detector.
2. **Traffic Intelligence (`src/training/train_traffic.py`)**
   - Predicts hourly **traffic volume** and classifies **congestion** (`Low`, `Moderate`, `High`, `Severe`).
   - Algorithms: Ridge Baseline, Random Forest, Gradient Boosting, XGBoost, Isolation Forest.
3. **Road Accident Risk Intelligence (`src/training/train_safety.py`)**
   - Classifies road segment risk (`Low`, `Moderate`, `High`) strictly from physical road geometry, lighting, weather & time (preventing target leakage).
   - Algorithms: Logistic Regression Baseline, Random Forest, XGBoost (balanced class weights inside training).
4. **Smart Water Demand Prediction (`src/training/train_utilities.py`)**
   - Predicts daily city water demand (MLD) and supply-demand stress; detects anomalous demand spikes via Isolation Forest.
   - Algorithms: Linear Regression, Random Forest, XGBoost, Isolation Forest.
5. **Electricity Consumption Intelligence (`src/training/train_utilities.py`)**
   - Predicts daily grid load (MW) from cooling degree days, humidity, calendar & lagged load; detects peak anomalies via Isolation Forest.
6. **Urban Growth & Population Intelligence (`src/training/train_utilities.py`)**
   - Forecasts city agglomeration population and built-up area expansion (temporal split <= 2018 vs 2019-2025).
7. **Geospatial Facility Accessibility (`src/training/train_utilities.py`)**
   - Computes Haversine distances & density for Hospitals, Schools, Transit, Parks, Markets, Emergency services and clusters zones via **KMeans (k=3)** evaluated with Silhouette Score & Davies-Bouldin Index.

### Observed Held-Out Evaluation Results (`models/artifacts/model_registry.json`)

| Module | Target | Best Algorithm | Observed Test Metrics |
| :--- | :--- | :--- | :--- |
| **Air Quality** (`REAL_API`) | Next-Day PM2.5 | `LinearRegression` | MAE `7.09`, RMSE `11.06`, R² `0.8848` |
| **Air Quality** (`REAL_API`) | Next-Day PM10 | `LinearRegression` | MAE `15.37`, RMSE `33.90`, R² `0.6713` |
| **Air Quality** (`REAL_API`) | Next-Day CPCB AQI | `LinearRegression` | MAE `15.96`, RMSE `28.63`, R² `0.8226` |
| **Air Quality** (`REAL_API`) | AQI Category (6-class) | `XGBoostClassifier` | Acc `75.4%`, F1 `0.7506`, AUC `0.9284` |
| **Traffic** (`DEMO`) | Traffic Volume | `RandomForestRegressor` | MAE `163.3`, RMSE `268.0`, R² `0.9619` |
| **Traffic** (`DEMO`) | Congestion Level (4-class) | `HistGradientBoostingClassifier` | Acc `88.6%`, F1 `0.8862`, AUC `0.9791` |
| **Road Safety** (`DEMO`) | Accident Risk (3-class) | `XGBoostClassifier` | Acc `85.4%`, F1 `0.8464`, AUC `0.9192` |
| **Water** (`DEMO`) | Daily Demand (MLD) | `XGBoostRegressor` | MAE `68.0`, RMSE `128.4`, R² `0.9896` |
| **Energy** (`DEMO`) | Daily Load (MW) | `XGBoostRegressor` | MAE `118.3`, RMSE `214.9`, R² `0.9812` |
| **Urban Growth** (`REAL_REF`) | City Population | `XGBoostRegressor` | R² `0.9414` |
| **Urban Growth** (`REAL_REF`) | Built-Up Area (km²) | `XGBoostRegressor` | MAE `46.0`, RMSE `58.4`, R² `0.9605` |
| **Accessibility** (`CURATED_FALLBACK`) | 36-Zone Clustering | `KMeans (k=3)` | Silhouette `0.2805`, DB Index `1.2741` |

---

## 5. Windows PowerShell Installation & Execution

```powershell
# 1. Navigate to project root
cd "C:\Users\Samsriya\OneDrive\Desktop\Urban Intelligence"

# 2. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run Phase 2 data ingestion (fetches Open-Meteo, OSM Overpass, World Bank, OpenCity/DataMeet)
python -m src.data_ingestion.pipeline

# 5. Train & evaluate all ML pipelines
python -m src.training.run_training

# 6. Run automated test suite
pytest -v

# 7. Launch the Urban Intelligence web application
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 6. Limitations & Future Improvements

- **Atmospheric Grid Scale**: Open-Meteo CAMS (~11 km) captures neighborhood gradients but is coarser than street-level CAAQMS monitors.
- **Benchmark Telemetry**: Hourly traffic loop counts and daily utility SCADA feeds are not uniformly open across all 6 Indian cities; `data/demo/` isolates weather- and OSM-anchored benchmarks from real datasets in `data/processed/`.
- **Future Extensions**: Integration of live IUDX / CPCB authenticated sensor streams, GTFS transit schedules, and international cities via `config.py`.
