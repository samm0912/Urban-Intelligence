"""Ingestion of real Indian municipal open datasets from OpenCity India (CKAN) & DataMeet spatial files."""

from pathlib import Path
import json
import requests
import pandas as pd

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR
from src.utils import fetch_json_cached


OPENCITY_CKAN_SEARCH = "https://data.opencity.in/api/3/action/package_search"

SEARCH_TOPICS = {
    "pune_water": "Pune water consumption",
    "bescom_electricity": "BESCOM consumption",
    "bengaluru_accidents": "Bengaluru road crashes accidents",
    "swachh_survekshan": "Swachh Survekshan",
}

WARD_GEOJSON_URLS = {
    "bengaluru": "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Bangalore/BBMP.geojson",
    "pune": "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Pune/pune-admin-wards_2017.geojson",
    "mumbai": "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Mumbai/BMC_Wards.geojson",
    "delhi": "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Delhi/Delhi_Wards.geojson",
    "chennai": "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Chennai/Wards.geojson",
    "hyderabad": "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Hyderabad/ghmc-wards.geojson",
}


def discover_and_download_opencity() -> dict[str, dict]:
    """Query OpenCity CKAN API and download CSV resources when directly accessible."""
    catalog_summary = {}
    for key, query in SEARCH_TOPICS.items():
        try:
            res = fetch_json_cached(
                OPENCITY_CKAN_SEARCH,
                params={"q": query, "rows": 5},
                cache_key=f"opencity_search_{key}",
                timeout=8,
                retries=1,
            )
            packages = res.get("result", {}).get("results", [])
            downloaded_files = []
            for pkg in packages[:2]:
                for r in pkg.get("resources", []):
                    fmt = str(r.get("format", "")).upper()
                    url = r.get("url", "")
                    if fmt in ("CSV", "GEOJSON", "JSON") and url:
                        fname = f"opencity_{key}_{r.get('id', 'res')[:8]}.{fmt.lower()}"
                        dest = RAW_DATA_DIR / fname
                        if not dest.exists():
                            try:
                                resp = requests.get(url, timeout=30)
                                if resp.status_code == 200 and len(resp.content) > 100:
                                    dest.write_bytes(resp.content)
                                    downloaded_files.append(str(dest.name))
                            except Exception:
                                pass
                        else:
                            downloaded_files.append(str(dest.name))
            catalog_summary[key] = {
                "packages_found": len(packages),
                "titles": [p.get("title") for p in packages[:3]],
                "downloaded_files": downloaded_files,
            }
        except Exception as exc:
            catalog_summary[key] = {"packages_found": 0, "error": str(exc), "downloaded_files": []}

    with open(PROCESSED_DATA_DIR / "opencity_catalog_summary.json", "w", encoding="utf-8") as f:
        json.dump(catalog_summary, f, indent=2)
    return catalog_summary


def download_ward_geojsons() -> dict[str, str]:
    """Download real municipal ward GeoJSON boundaries from DataMeet Municipal Spatial Data."""
    saved = {}
    for city_id, url in WARD_GEOJSON_URLS.items():
        dest = EXTERNAL_DATA_DIR / f"{city_id}_wards.geojson"
        if dest.exists() and dest.stat().st_size > 200:
            saved[city_id] = str(dest.name)
            continue
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and "FeatureCollection" in resp.text[:500]:
                dest.write_bytes(resp.content)
                saved[city_id] = str(dest.name)
        except Exception as exc:
            print(f"[GeoJSON] Optional ward file for {city_id} not fetched: {exc}")
    return saved
