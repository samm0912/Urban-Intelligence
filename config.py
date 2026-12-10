"""Central configuration for Urban Intelligence platform."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / "data" / "cache" / "mpl"))

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
DEMO_DATA_DIR = DATA_DIR / "demo"
CACHE_DIR = DATA_DIR / "cache"

MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "static" / "reports"

for _dir in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    DEMO_DATA_DIR,
    CACHE_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "urban-intelligence-local-secret")
    PORT = int(os.getenv("PORT", 5000))
    DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"
    OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "")
    DATA_GOV_IN_API_KEY = os.getenv("DATA_GOV_IN_API_KEY", "")
    CACHE_TTL_SECONDS = 3600 * 12


# Supported cities (Indian cities prioritized; architecture supports global expansion)
CITIES = {
    "bengaluru": {
        "id": "bengaluru",
        "name": "Bengaluru",
        "state": "Karnataka",
        "country": "India",
        "country_code": "IND",
        "lat": 12.9716,
        "lon": 77.5946,
        "bbox": [12.8340, 77.4601, 13.1436, 77.7840],  # [south, west, north, east]
        "area_sq_km": 741.0,
        "elevation_m": 920,
        "climate_zone": "Tropical Savanna (Moderate Plateau)",
        "timezone": "Asia/Kolkata",
        "census_pop_2011": 8443675,
        "zones": [
            {"id": "blr_central", "name": "Central Business District (MG Road / Shivajinagar)", "lat": 12.9762, "lon": 77.6033, "type": "Commercial Core"},
            {"id": "blr_east", "name": "Whitefield & Mahadevapura", "lat": 12.9698, "lon": 77.7499, "type": "IT Corridor"},
            {"id": "blr_south", "name": "Koramangala & Jayanagar", "lat": 12.9352, "lon": 77.6245, "type": "Mixed Residential"},
            {"id": "blr_north", "name": "Yelahanka & Hebbal", "lat": 13.0654, "lon": 77.5946, "type": "Suburban Growth"},
            {"id": "blr_west", "name": "Rajajinagar & Peenya Industrial", "lat": 13.0285, "lon": 77.5197, "type": "Industrial & Residential"},
            {"id": "blr_se", "name": "Electronic City & Bommanahalli", "lat": 12.8452, "lon": 77.6602, "type": "Tech & Peri-Urban"},
        ],
    },
    "delhi": {
        "id": "delhi",
        "name": "Delhi",
        "state": "NCT Delhi",
        "country": "India",
        "country_code": "IND",
        "lat": 28.6139,
        "lon": 77.2090,
        "bbox": [28.4125, 76.8388, 28.8833, 77.3479],
        "area_sq_km": 1484.0,
        "elevation_m": 216,
        "climate_zone": "Semi-Arid Continental",
        "timezone": "Asia/Kolkata",
        "census_pop_2011": 16787941,
        "zones": [
            {"id": "del_central", "name": "Connaught Place & New Delhi", "lat": 28.6315, "lon": 77.2167, "type": "Administrative Core"},
            {"id": "del_north", "name": "Civil Lines & Rohini", "lat": 28.7041, "lon": 77.1025, "type": "High-Density Residential"},
            {"id": "del_east", "name": "Anand Vihar & Shahdara", "lat": 28.6469, "lon": 77.3160, "type": "Transit & Industrial"},
            {"id": "del_south", "name": "Saket & Hauz Khas", "lat": 28.5245, "lon": 77.2066, "type": "Institutional & Green"},
            {"id": "del_west", "name": "Dwarka & Janakpuri", "lat": 28.5921, "lon": 77.0460, "type": "Planned Sub-City"},
            {"id": "del_okhla", "name": "Okhla & Badarpur Corridor", "lat": 28.5355, "lon": 77.2732, "type": "Industrial Hub"},
        ],
    },
    "mumbai": {
        "id": "mumbai",
        "name": "Mumbai",
        "state": "Maharashtra",
        "country": "India",
        "country_code": "IND",
        "lat": 19.0760,
        "lon": 72.8777,
        "bbox": [18.8928, 72.7757, 19.2716, 72.9919],
        "area_sq_km": 603.4,
        "elevation_m": 14,
        "climate_zone": "Tropical Wet & Dry (Coastal Monsoon)",
        "timezone": "Asia/Kolkata",
        "census_pop_2011": 12442373,
        "zones": [
            {"id": "mum_south", "name": "Colaba & Fort (South Mumbai)", "lat": 18.9322, "lon": 72.8264, "type": "Heritage Financial Core"},
            {"id": "mum_central", "name": "Dadar, Parel & BKC", "lat": 19.0596, "lon": 72.8656, "type": "Commercial & Transit Hub"},
            {"id": "mum_west", "name": "Andheri & Bandra West", "lat": 19.1136, "lon": 72.8697, "type": "Dense Mixed Urban"},
            {"id": "mum_east", "name": "Chembur & Trombay", "lat": 19.0522, "lon": 72.9005, "type": "Industrial & Port"},
            {"id": "mum_north_w", "name": "Borivali & Kandivali", "lat": 19.2307, "lon": 72.8567, "type": "Suburban & National Park Edge"},
            {"id": "mum_north_e", "name": "Mulund & Bhandup", "lat": 19.1726, "lon": 72.9425, "type": "Eastern Suburbs"},
        ],
    },
    "pune": {
        "id": "pune",
        "name": "Pune",
        "state": "Maharashtra",
        "country": "India",
        "country_code": "IND",
        "lat": 18.5204,
        "lon": 73.8567,
        "bbox": [18.4135, 73.7380, 18.6360, 73.9860],
        "area_sq_km": 516.2,
        "elevation_m": 560,
        "climate_zone": "Hot Semi-Arid / Tropical Plateau",
        "timezone": "Asia/Kolkata",
        "census_pop_2011": 3124458,
        "zones": [
            {"id": "pun_central", "name": "Shivajinagar & Deccan", "lat": 18.5308, "lon": 73.8475, "type": "Civic & Educational Core"},
            {"id": "pun_west", "name": "Hinjewadi & Baner", "lat": 18.5913, "lon": 73.7389, "type": "IT Park Corridor"},
            {"id": "pun_east", "name": "Kharadi & Viman Nagar", "lat": 18.5538, "lon": 73.9477, "type": "Airport & Tech Hub"},
            {"id": "pun_south", "name": "Katraj & Sinhagad Road", "lat": 18.4575, "lon": 73.8508, "type": "Residential Expansion"},
            {"id": "pun_se", "name": "Hadapsar & Magarpatta", "lat": 18.5089, "lon": 73.9259, "type": "Township & Industrial"},
            {"id": "pun_north", "name": "Pimpri-Chinchwad Edge (Aundh/Bhosari)", "lat": 18.6186, "lon": 73.8037, "type": "Manufacturing Belt"},
        ],
    },
    "hyderabad": {
        "id": "hyderabad",
        "name": "Hyderabad",
        "state": "Telangana",
        "country": "India",
        "country_code": "IND",
        "lat": 17.3850,
        "lon": 78.4867,
        "bbox": [17.2400, 78.2800, 17.5600, 78.6400],
        "area_sq_km": 650.0,
        "elevation_m": 542,
        "climate_zone": "Tropical Wet & Dry / Semi-Arid",
        "timezone": "Asia/Kolkata",
        "census_pop_2011": 6809970,
        "zones": [
            {"id": "hyd_central", "name": "Khairatabad & Banjara Hills", "lat": 17.4156, "lon": 78.4347, "type": "Central Urban Core"},
            {"id": "hyd_west", "name": "HITEC City & Gachibowli", "lat": 17.4401, "lon": 78.3489, "type": "Cyberabad IT Corridor"},
            {"id": "hyd_south", "name": "Charminar & Old City", "lat": 17.3616, "lon": 78.4747, "type": "Historic High-Density"},
            {"id": "hyd_ne", "name": "Secunderabad & Uppal", "lat": 17.4399, "lon": 78.4983, "type": "Twin City Transit Hub"},
            {"id": "hyd_nw", "name": "Kukatpally & Miyapur", "lat": 17.4948, "lon": 78.3996, "type": "Fast-Growing Residential"},
            {"id": "hyd_se", "name": "LB Nagar & Shamshabad Corridor", "lat": 17.3457, "lon": 78.5522, "type": "Peri-Urban Belt"},
        ],
    },
    "chennai": {
        "id": "chennai",
        "name": "Chennai",
        "state": "Tamil Nadu",
        "country": "India",
        "country_code": "IND",
        "lat": 13.0827,
        "lon": 80.2707,
        "bbox": [12.9000, 80.1200, 13.2300, 80.3300],
        "area_sq_km": 426.0,
        "elevation_m": 6,
        "climate_zone": "Tropical Wet & Dry (Northeast Monsoon)",
        "timezone": "Asia/Kolkata",
        "census_pop_2011": 4646732,
        "zones": [
            {"id": "chn_central", "name": "George Town & Egmore", "lat": 13.0850, "lon": 80.2785, "type": "Port & Historic Core"},
            {"id": "chn_south", "name": "Adyar & Velachery", "lat": 12.9815, "lon": 80.2180, "type": "Institutional & Flood-Prone"},
            {"id": "chn_omr", "name": "Sholinganallur & OMR IT Corridor", "lat": 12.9010, "lon": 80.2279, "type": "IT Expressway"},
            {"id": "chn_west", "name": "Ambattur & Anna Nagar", "lat": 13.0982, "lon": 80.1619, "type": "Industrial & Planned Residential"},
            {"id": "chn_north", "name": "Tondiarpet & Ennore", "lat": 13.1300, "lon": 80.2900, "type": "Industrial & Coastal"},
            {"id": "chn_sw", "name": "Guindy & Tambaram Corridor", "lat": 13.0067, "lon": 80.2206, "type": "Industrial & Transit"},
        ],
    },
}

DEFAULT_CITY_ID = "bengaluru"
