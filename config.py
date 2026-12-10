"""Central configuration for Urban Intelligence platform."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
DEMO_DATA_DIR = DATA_DIR / "demo"
CACHE_DIR = Path("/tmp/urban_cache") if IS_VERCEL else (DATA_DIR / "cache")

MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
REPORTS_DIR = Path("/tmp/urban_reports") if IS_VERCEL else (BASE_DIR / "static" / "reports")

os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "mpl"))

if IS_VERCEL:
    for _dir in [CACHE_DIR, REPORTS_DIR]:
        _dir.mkdir(parents=True, exist_ok=True)
else:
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


# 6 Indian Metros with 10 real neighborhoods/zones each (60 zones total)
CITIES = {
    "bengaluru": {
        "id": "bengaluru",
        "name": "Bengaluru",
        "state": "Karnataka",
        "country": "India",
        "country_code": "IND",
        "lat": 12.9716,
        "lon": 77.5946,
        "bbox": [12.8340, 77.4601, 13.1436, 77.7840],
        "area_sq_km": 741.0,
        "elevation_m": 920,
        "climate_zone": "Tropical Savanna (Moderate Plateau)",
        "timezone": "Asia/Kolkata",
        "census_pop_2011": 8443675,
        "zones": [
            {"id": "blr_central", "name": "MG Road & Shivajinagar", "lat": 12.9762, "lon": 77.6033, "type": "Commercial Core"},
            {"id": "blr_east", "name": "Whitefield & ITPL", "lat": 12.9698, "lon": 77.7499, "type": "IT Corridor"},
            {"id": "blr_south", "name": "Koramangala & HSR", "lat": 12.9252, "lon": 77.6345, "type": "Mixed Residential"},
            {"id": "blr_north", "name": "Yelahanka & Hebbal", "lat": 13.0654, "lon": 77.5946, "type": "Suburban Growth"},
            {"id": "blr_west", "name": "Rajajinagar & Peenya", "lat": 13.0285, "lon": 77.5197, "type": "Industrial & Residential"},
            {"id": "blr_se", "name": "Electronic City", "lat": 12.8452, "lon": 77.6602, "type": "Tech & Peri-Urban"},
            {"id": "blr_indira", "name": "Indiranagar & Domlur", "lat": 12.9784, "lon": 77.6408, "type": "Commercial & Transit Hub"},
            {"id": "blr_jayanagar", "name": "Jayanagar & JP Nagar", "lat": 12.9150, "lon": 77.5838, "type": "Mixed Residential"},
            {"id": "blr_marath", "name": "Marathahalli & Bellandur", "lat": 12.9369, "lon": 77.6914, "type": "IT Corridor"},
            {"id": "blr_kengeri", "name": "Kengeri & Rajarajeshwari", "lat": 12.9175, "lon": 77.4926, "type": "Residential Expansion"},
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
            {"id": "del_okhla", "name": "Okhla & Badarpur", "lat": 28.5355, "lon": 77.2732, "type": "Industrial Hub"},
            {"id": "del_old", "name": "Chandni Chowk & Karol Bagh", "lat": 28.6517, "lon": 77.1920, "type": "Historic High-Density"},
            {"id": "del_vasant", "name": "Vasant Kunj & Aerocity", "lat": 28.5400, "lon": 77.1365, "type": "Airport & Tech Hub"},
            {"id": "del_mayur", "name": "Mayur Vihar & Laxmi Nagar", "lat": 28.6130, "lon": 77.2910, "type": "Dense Mixed Urban"},
            {"id": "del_narela", "name": "Pitampura & Narela Edge", "lat": 28.7380, "lon": 77.1320, "type": "Suburban Growth"},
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
            {"id": "mum_south", "name": "Colaba & Fort", "lat": 18.9322, "lon": 72.8264, "type": "Heritage Financial Core"},
            {"id": "mum_central", "name": "Dadar, Parel & BKC", "lat": 19.0596, "lon": 72.8656, "type": "Commercial & Transit Hub"},
            {"id": "mum_west", "name": "Andheri & Bandra West", "lat": 19.1136, "lon": 72.8497, "type": "Dense Mixed Urban"},
            {"id": "mum_east", "name": "Chembur & Trombay", "lat": 19.0522, "lon": 72.9005, "type": "Industrial & Port"},
            {"id": "mum_north_w", "name": "Borivali & Kandivali", "lat": 19.2307, "lon": 72.8567, "type": "Suburban & National Park Edge"},
            {"id": "mum_north_e", "name": "Mulund & Bhandup", "lat": 19.1726, "lon": 72.9425, "type": "Eastern Suburbs"},
            {"id": "mum_powai", "name": "Powai & Vikhroli", "lat": 19.1176, "lon": 72.9060, "type": "IT Corridor"},
            {"id": "mum_malad", "name": "Goregaon & Malad", "lat": 19.1750, "lon": 72.8490, "type": "High-Density Residential"},
            {"id": "mum_worli", "name": "Worli & Lower Parel", "lat": 19.0010, "lon": 72.8250, "type": "Commercial Core"},
            {"id": "mum_kurla", "name": "Kurla & Ghatkopar", "lat": 19.0820, "lon": 72.8930, "type": "Transit & Industrial"},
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
            {"id": "pun_west", "name": "Hinjewadi & Baner", "lat": 18.5713, "lon": 73.7589, "type": "IT Park Corridor"},
            {"id": "pun_east", "name": "Kharadi & Viman Nagar", "lat": 18.5538, "lon": 73.9377, "type": "Airport & Tech Hub"},
            {"id": "pun_south", "name": "Katraj & Sinhagad Rd", "lat": 18.4575, "lon": 73.8508, "type": "Residential Expansion"},
            {"id": "pun_se", "name": "Hadapsar & Magarpatta", "lat": 18.5089, "lon": 73.9259, "type": "Township & Industrial"},
            {"id": "pun_north", "name": "Aundh & Bhosari Edge", "lat": 18.6050, "lon": 73.8137, "type": "Manufacturing Belt"},
            {"id": "pun_kothrud", "name": "Kothrud & Warje", "lat": 18.5018, "lon": 73.8105, "type": "Mixed Residential"},
            {"id": "pun_koregaon", "name": "Koregaon Park & Camp", "lat": 18.5260, "lon": 73.8880, "type": "Commercial Core"},
            {"id": "pun_wakad", "name": "Wakad & Balewadi", "lat": 18.5900, "lon": 73.7700, "type": "Fast-Growing Residential"},
            {"id": "pun_kondhwa", "name": "Kondhwa & Wanowrie", "lat": 18.4750, "lon": 73.8920, "type": "Suburban Growth"},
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
            {"id": "hyd_ne", "name": "Secunderabad & Begumpet", "lat": 17.4420, "lon": 78.4883, "type": "Twin City Transit Hub"},
            {"id": "hyd_nw", "name": "Kukatpally & Miyapur", "lat": 17.4948, "lon": 78.3996, "type": "Fast-Growing Residential"},
            {"id": "hyd_se", "name": "LB Nagar & Dilsukhnagar", "lat": 17.3557, "lon": 78.5422, "type": "Peri-Urban Belt"},
            {"id": "hyd_jubilee", "name": "Jubilee Hills & Madhapur", "lat": 17.4325, "lon": 78.4071, "type": "Commercial & Media Hub"},
            {"id": "hyd_uppal", "name": "Uppal & Tarnaka", "lat": 17.4120, "lon": 78.5500, "type": "Industrial & Residential"},
            {"id": "hyd_kondapur", "name": "Kondapur & Hafeezpet", "lat": 17.4680, "lon": 78.3620, "type": "IT Corridor"},
            {"id": "hyd_sham", "name": "Attapur & Rajendranagar", "lat": 17.3420, "lon": 78.4220, "type": "Suburban Growth"},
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
            {"id": "chn_south", "name": "Adyar & Velachery", "lat": 12.9815, "lon": 80.2280, "type": "Institutional & Flood-Prone"},
            {"id": "chn_omr", "name": "Sholinganallur & OMR", "lat": 12.9110, "lon": 80.2279, "type": "IT Expressway"},
            {"id": "chn_west", "name": "Ambattur & Anna Nagar", "lat": 13.0920, "lon": 80.1819, "type": "Industrial & Planned Residential"},
            {"id": "chn_north", "name": "Tondiarpet & Ennore", "lat": 13.1380, "lon": 80.2920, "type": "Industrial & Coastal"},
            {"id": "chn_sw", "name": "Guindy & St. Thomas Mt", "lat": 13.0067, "lon": 80.2106, "type": "Industrial & Transit"},
            {"id": "chn_tnagar", "name": "T. Nagar & Mylapore", "lat": 13.0405, "lon": 80.2450, "type": "Commercial Core"},
            {"id": "chn_porur", "name": "Porur & Valasaravakkam", "lat": 13.0382, "lon": 80.1565, "type": "Residential Expansion"},
            {"id": "chn_perambur", "name": "Perambur & Kolathur", "lat": 13.1160, "lon": 80.2240, "type": "High-Density Residential"},
            {"id": "chn_tambaram", "name": "Chromepet & Tambaram", "lat": 12.9450, "lon": 80.1350, "type": "Peri-Urban Belt"},
        ],
    },
}

DEFAULT_CITY_ID = "bengaluru"
