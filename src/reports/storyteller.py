"""Urban Data Storyteller & PDF Report Exporter."""

from datetime import datetime
from pathlib import Path
import json
import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from config import ARTIFACTS_DIR, CITIES, DEMO_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.prediction.predictor import forecast_7_days
from src.recommendations.engine import generate_risk_radar_and_recommendations
from src.simulation.city_brain import compute_city_brain_scores


def generate_city_story(city_id: str) -> dict:
    """Create a structured, evidence-grounded narrative report for a city."""
    city = CITIES[city_id]
    brain = compute_city_brain_scores(city_id)
    radar = generate_risk_radar_and_recommendations(city_id)
    fc = forecast_7_days(city_id)

    aq_df = pd.read_parquet(PROCESSED_DATA_DIR / "air_quality_zone_daily.parquet")
    tr_df = pd.read_parquet(DEMO_DATA_DIR / "traffic_zone_hourly_demo.parquet")
    acc_df = pd.read_parquet(PROCESSED_DATA_DIR / "zone_accessibility.parquet")
    gr_df = pd.read_parquet(PROCESSED_DATA_DIR / "city_urban_growth.parquet")

    c_aq = aq_df[aq_df["city_id"] == city_id]
    c_tr = tr_df[(tr_df["city_id"] == city_id) & (tr_df["hour"].isin([9, 18]))]
    c_acc = acc_df[acc_df["city_id"] == city_id]
    c_gr = gr_df[gr_df["city_id"] == city_id].sort_values("year")

    top_aq_zone = c_aq.groupby("zone_name")["indian_aqi"].mean().idxmax()
    top_aq_val = float(c_aq.groupby("zone_name")["indian_aqi"].mean().max())
    top_tr_zone = c_tr.groupby("zone_name")["vc_ratio"].mean().idxmax()
    top_tr_vc = float(c_tr.groupby("zone_name")["vc_ratio"].mean().max())
    weak_acc_zone = c_acc.sort_values("overall_accessibility_score").iloc[0]["zone_name"]
    weak_acc_score = float(c_acc.sort_values("overall_accessibility_score").iloc[0]["overall_accessibility_score"])

    pop_2025 = int(c_gr[c_gr["year"] == 2025]["population"].iloc[0]) if not c_gr[c_gr["year"] == 2025].empty else city["census_pop_2011"]
    fc_days = fc.get("forecast", [])
    avg_fc_aqi = round(sum(d["predicted_aqi"] for d in fc_days) / max(len(fc_days), 1), 1)

    sections = [
        {
            "heading": "Executive City Brain Summary",
            "narrative": (
                f"{city['name']} ({city['state']}) achieves an Overall City Intelligence Score of "
                f"{brain['indices']['overall_city_intelligence_score']}/100. Environmental Health stands at "
                f"{brain['indices']['environmental_health_index']}/100, Mobility at {brain['indices']['mobility_index']}/100, "
                f"and Infrastructure Accessibility at {brain['indices']['infrastructure_index']}/100."
            ),
        },
        {
            "heading": "Key Environmental & Mobility Findings",
            "narrative": (
                f"Sub-city atmospheric analysis (Open-Meteo CAMS ~11 km grid) shows pollution pressure is highest around "
                f"{top_aq_zone} (mean Indian AQI {top_aq_val:.1f}). Traffic congestion concentrates around {top_tr_zone} "
                f"with an average peak-hour volume-to-capacity ratio of {top_tr_vc:.2f}, flagging it as a priority corridor "
                f"for signal timing and transit priority investigation."
            ),
        },
        {
            "heading": "Facility Equity & Urban Growth Trajectory",
            "narrative": (
                f"OpenStreetMap geospatial clustering identifies {weak_acc_zone} as having the lowest composite facility "
                f"accessibility score ({weak_acc_score:.1f}/100). At the agglomeration scale, {city['name']} has grown to an "
                f"estimated {pop_2025:,} residents (2025 UN/Census anchor), increasing structural demand on water and power networks."
            ),
        },
        {
            "heading": "7-Day ML Forecast & Anomaly Signals",
            "narrative": (
                f"Coupling live 7-day meteorology with trained ML regressors projects an average 7-day Indian AQI of {avg_fc_aqi}. "
                f"Isolation Forest detectors flagged {radar['anomaly_counts'].get('air_quality', 0)} air-quality, "
                f"{radar['anomaly_counts'].get('water', 0)} water-demand, and {radar['anomaly_counts'].get('energy', 0)} "
                f"electricity-load anomaly episodes across the monitoring horizon."
            ),
        },
        {
            "heading": "Data Provenance & Limitations",
            "narrative": (
                "Air quality (Open-Meteo CAMS ~11 km), weather (ERA5), and facility locations (OpenStreetMap POIs) are real "
                "public datasets. Population figures are strictly city/agglomeration totals and are never extrapolated to wards. "
                "Hourly traffic, daily water, daily electricity, and road segment risk tables reside in data/demo/ as calibrated "
                "benchmarks anchored to real weather and OSM road geometry."
            ),
        },
    ]

    return {
        "city_id": city_id,
        "city_name": city["name"],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "brain_scores": brain["indices"],
        "sections": sections,
        "recommendations": radar["recommendations"],
        "risk_alerts": radar["risk_alerts"],
    }


def _ascii_safe(text: str) -> str:
    return str(text).encode("latin-1", "replace").decode("latin-1")


def export_city_pdf_report(city_id: str) -> Path:
    """Export the generated Urban Data Storyteller report to a formatted PDF file."""
    story = generate_city_story(city_id)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(12, 23, 42)
    pdf.rect(0, 0, 210, 34, "F")
    pdf.set_text_color(34, 211, 238)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(12, 8)
    pdf.cell(0, 10, _ascii_safe(f"URBAN INTELLIGENCE - {story['city_name'].upper()} CITY REPORT"))
    pdf.set_text_color(203, 213, 225)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(12, 19)
    pdf.cell(0, 8, _ascii_safe(f"AI-Powered City Brain Diagnostic & Forecast | Generated: {story['generated_at']}"))

    pdf.set_y(40)
    pdf.set_text_color(15, 23, 42)

    # Indices summary table
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "City Brain Intelligence Indices (0-100 Scale)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    for k, v in story["brain_scores"].items():
        label = k.replace("_", " ").title()
        pdf.cell(120, 6, _ascii_safe(f"  - {label}"), border=0)
        pdf.cell(40, 6, _ascii_safe(f"{v} / 100"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(4)
    for sec in story["sections"]:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(14, 116, 144)
        pdf.cell(0, 8, _ascii_safe(sec["heading"]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 5.5, _ascii_safe(sec["narrative"]))
        pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(14, 116, 144)
    pdf.cell(0, 8, "Priority Smart City Recommendations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    for rec in story["recommendations"]:
        pdf.multi_cell(0, 5, _ascii_safe(f"[{rec['priority']}] {rec['title']} -- {rec['reason']} (Limitation: {rec['evidence_limitations']})"))
        pdf.ln(1.5)

    out_path = REPORTS_DIR / f"urban_intelligence_{city_id}_report.pdf"
    pdf.output(str(out_path))
    return out_path
