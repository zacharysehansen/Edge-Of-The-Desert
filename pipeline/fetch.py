"""Download the raw inputs for ticket 01. Every function skips work already done,
so the script can be rerun. Nothing downloaded here is committed."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import requests

from pipeline.paths import RAW

UA = {"User-Agent": "edge-of-the-desert-research/0.1"}

# ADWR Groundwater Site Inventory, the July 2026 release linked from azwater.gov/gis
GWSI_URL = "https://www.azwater.gov/sites/default/files/zip/GWSI_ZIP_20260714.zip"
SUBBASINS_URL = (
    "https://services.arcgis.com/C34zQ7veRS0V1t04/arcgis/rest/services/"
    "ADWR_Groundwater_Subbasin_2024/FeatureServer/0/query"
)
NHD_FLOWLINES_URL = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6/query"
USGS_FIELD_URL = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items"

# Tucson AMA plus a margin, west, south, east, north
TUCSON_BBOX = (-111.75, 31.70, -110.45, 32.75)
# The river corridor north of Pima Mine Road; a smaller box keeps the NHD query fast
RIVER_BBOX = (-111.4, 31.9, -110.7, 32.55)


def _get(url: str, **kw) -> requests.Response:
    for attempt in range(5):
        try:
            r = requests.get(url, headers=UA, timeout=180, **kw)
        except requests.exceptions.Timeout:
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"gave up on {url}")


def gwsi() -> Path:
    """Download and unpack GWSI. Returns the folder holding Data_Tables."""
    out = RAW / "gwsi"
    zpath = RAW / Path(GWSI_URL).name
    if not (out / "Data_Tables" / "GWSI_WW_LEVELS.xlsx").exists():
        RAW.mkdir(parents=True, exist_ok=True)
        if not zpath.exists():
            zpath.write_bytes(_get(GWSI_URL).content)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
    return out


def subbasins() -> Path:
    """ADWR groundwater subbasins for the Tucson AMA (Avra Valley, Upper Santa Cruz)."""
    path = RAW / "adwr_subbasins_tucson.geojson"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        r = _get(SUBBASINS_URL, params={
            "where": "NAME_ABBR IN ('AVR','USC')", "outFields": "NAME_ABBR,SUBBASIN_NAME",
            "outSR": 4326, "f": "geojson"})
        path.write_text(r.text)
    return path


def rivers() -> Path:
    """NHD flowlines of the Santa Cruz River and Rillito River near Tucson."""
    path = RAW / "nhd_santacruz_rillito.geojson"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        w, s, e, n = RIVER_BBOX
        r = _get(NHD_FLOWLINES_URL, params={
            "where": "GNIS_NAME IN ('Santa Cruz River','Rillito River')",
            "geometry": f"{w},{s},{e},{n}", "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "outSR": 4326, "outFields": "GNIS_NAME", "f": "geojson"})
        path.write_text(r.text)
    return path


def usgs_levels() -> Path:
    """USGS field measurements of depth to water (parameter 72019) in the bbox."""
    path = RAW / "usgs_field_levels_tucson.jsonl"
    if path.exists():
        return path
    RAW.mkdir(parents=True, exist_ok=True)
    keep = ("monitoring_location_id", "time", "value", "qualifier", "approval_status",
            "observing_procedure_code")
    url = USGS_FIELD_URL
    params = {"f": "json", "bbox": ",".join(map(str, TUCSON_BBOX)),
              "parameter_code": "72019", "limit": 10000}
    tmp = path.with_suffix(".part")
    with tmp.open("w") as fh:
        while url:
            d = _get(url, params=params).json()
            for f in d.get("features", []):
                p = f["properties"]
                row = {k: p.get(k) for k in keep}
                row["lon"], row["lat"] = (f.get("geometry") or {}).get("coordinates", (None, None))
                fh.write(json.dumps(row) + "\n")
            url = next((l["href"] for l in d.get("links", []) if l.get("rel") == "next"), None)
            params = None
    tmp.rename(path)
    return path


if __name__ == "__main__":
    for fn in (gwsi, subbasins, rivers, usgs_levels):
        print(fn.__name__, fn())
