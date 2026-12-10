"""HTML page routes for all 15 Urban Intelligence Command Center views."""

from flask import Blueprint, render_template, request
from config import CITIES, DEFAULT_CITY_ID

pages_bp = Blueprint("pages", __name__)

NAV_ITEMS = [
    {"id": "overview", "label": "City Brain", "url": "/", "icon": "cpu", "group": "Command"},
    {"id": "digital_twin", "label": "Digital Twin Map", "url": "/digital-twin", "icon": "map", "group": "Command"},
    {"id": "traffic", "label": "Traffic Intelligence", "url": "/traffic", "icon": "activity", "group": "ML Modules"},
    {"id": "environment", "label": "Environmental & AQI", "url": "/environment", "icon": "wind", "group": "ML Modules"},
    {"id": "safety", "label": "Road Safety", "url": "/safety", "icon": "shield-alert", "group": "ML Modules"},
    {"id": "water", "label": "Water Intelligence", "url": "/water", "icon": "droplets", "group": "ML Modules"},
    {"id": "energy", "label": "Energy Intelligence", "url": "/energy", "icon": "zap", "group": "ML Modules"},
    {"id": "growth", "label": "Population & Growth", "url": "/growth", "icon": "trending-up", "group": "ML Modules"},
    {"id": "accessibility", "label": "Facility Access", "url": "/accessibility", "icon": "building-2", "group": "Geospatial"},
    {"id": "recommendations", "label": "Urban Recommendations", "url": "/recommendations", "icon": "compass", "group": "Intelligence"},
    {"id": "simulation", "label": "Future Simulator", "url": "/simulation", "icon": "sliders", "group": "Intelligence"},
    {"id": "comparison", "label": "City Comparison", "url": "/comparison", "icon": "git-compare", "group": "Intelligence"},
    {"id": "assistant", "label": "AI Urban Assistant", "url": "/assistant", "icon": "message-square", "group": "Intelligence"},
    {"id": "models", "label": "Model Performance", "url": "/models", "icon": "bar-chart-3", "group": "Governance"},
    {"id": "reports", "label": "Data & PDF Reports", "url": "/reports", "icon": "file-text", "group": "Governance"},
]


def _ctx(active_page: str):
    city_id = request.args.get("city", DEFAULT_CITY_ID)
    if city_id not in CITIES:
        city_id = DEFAULT_CITY_ID
    return {
        "active_page": active_page,
        "nav_items": NAV_ITEMS,
        "cities": CITIES,
        "selected_city_id": city_id,
        "selected_city": CITIES[city_id],
    }


@pages_bp.route("/")
def overview():
    return render_template("dashboard.html", **_ctx("overview"))


@pages_bp.route("/traffic")
def traffic():
    return render_template("traffic.html", **_ctx("traffic"))


@pages_bp.route("/environment")
def environment():
    return render_template("environment.html", **_ctx("environment"))


@pages_bp.route("/safety")
def safety():
    return render_template("safety.html", **_ctx("safety"))


@pages_bp.route("/water")
def water():
    return render_template("water.html", **_ctx("water"))


@pages_bp.route("/energy")
def energy():
    return render_template("energy.html", **_ctx("energy"))


@pages_bp.route("/growth")
def growth():
    return render_template("growth.html", **_ctx("growth"))


@pages_bp.route("/accessibility")
def accessibility():
    return render_template("accessibility.html", **_ctx("accessibility"))


@pages_bp.route("/recommendations")
def recommendations():
    return render_template("recommendations.html", **_ctx("recommendations"))


@pages_bp.route("/digital-twin")
def digital_twin():
    return render_template("digital_twin.html", **_ctx("digital_twin"))


@pages_bp.route("/simulation")
def simulation():
    return render_template("simulation.html", **_ctx("simulation"))


@pages_bp.route("/comparison")
def comparison():
    return render_template("comparison.html", **_ctx("comparison"))


@pages_bp.route("/assistant")
def assistant():
    return render_template("assistant.html", **_ctx("assistant"))


@pages_bp.route("/models")
def models():
    return render_template("model_performance.html", **_ctx("models"))


@pages_bp.route("/reports")
def reports():
    return render_template("reports.html", **_ctx("reports"))
