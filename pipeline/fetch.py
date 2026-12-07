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


WASH_NAMES = ("Santa Cruz River", "Rillito River", "Tanque Verde Creek", "Pantano Wash",
              "Sabino Creek", "Tanque Verde Wash", "Big Wash", "Brawley Wash", "Altar Wash",
              "Black Wash", "Los Robles Wash", "Agua Caliente Wash", "Rincon Creek")


def washes() -> Path:
    """NHD flowlines of the main washes the ADWR model gives stream recharge."""
    path = RAW / "nhd_washes_tucson.geojson"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        w, s, e, n = TUCSON_BBOX
        names = ",".join("'" + x.replace("'", "''") + "'" for x in WASH_NAMES)
        r = _get(NHD_FLOWLINES_URL, params={
            "where": f"GNIS_NAME IN ({names})",
            "geometry": f"{w},{s},{e},{n}", "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "outSR": 4326, "outFields": "GNIS_NAME", "f": "geojson"})
        path.write_text(r.text)
    return path


ADWR_FILES = "https://www.azwater.gov/sites/default/files/"
TUCSON_MODEL_FILES = {
    "Tucson2010_Final_v3_0.zip": "zip/Tucson2010_Final_v3_0.zip",
    "report_no24.pdf": "2022-12/Tucson%20Model%20Report_No_24_v2.pdf",
    "report_no24_appendixD.pdf": "2022-12/Tucson%20Model%20Report_No_24_AppendixD.pdf",
}


def adwr_tucson_model() -> Path:
    """ADWR Tucson AMA model, 1940 to 2010 update (Report No. 24), unpacked.

    Returns the folder; the model is in tuc2010/, and Appendix D's text is
    extracted with pdftotext (poppler) to report_no24_appendixD.txt.
    """
    import subprocess
    import zipfile

    d = RAW / "adwr_tucson_model"
    d.mkdir(parents=True, exist_ok=True)
    for name, rel in TUCSON_MODEL_FILES.items():
        if not (d / name).exists():
            (d / name).write_bytes(_get(ADWR_FILES + rel).content)
    if not (d / "tuc2010" / "Input" / "tuc4010.nam").exists():
        with zipfile.ZipFile(d / "Tucson2010_Final_v3_0.zip") as z:
            z.extractall(d / "tuc2010")
    txt = d / "report_no24_appendixD.txt"
    if not txt.exists():
        subprocess.run(["pdftotext", "-layout", str(d / "report_no24_appendixD.pdf"), str(txt)],
                       check=True)
    return d


AMA_SUPPLY_DEMAND_QUERY = ("https://app.azwater.gov/querycenter/query.aspx"
                           "?qrysessionid=8CF17C8B1CB88E14E0534C64850A39FA")


def _query_center_csv(url: str) -> bytes:
    """Export an ADWR Query Center grid as CSV by pressing its export button."""
    import html as _html
    import re

    s = requests.Session()
    s.headers.update(UA)
    page = s.get(url, timeout=600).text
    form = {}
    for tag in re.findall(r"<input[^>]+>", page):
        name, kind = re.search(r'name="([^"]+)"', tag), re.search(r'type="([^"]+)"', tag)
        if name and kind and kind.group(1).lower() == "hidden":
            value = re.search(r'value="([^"]*)"', tag)
            form[_html.unescape(name.group(1))] = _html.unescape(value.group(1)) if value else ""
    button = re.search(r'<input[^>]+name="([^"]+ExportToCsvButton)"[^>]*>', page)
    if 'type="image"' in button.group(0):
        form[button.group(1) + ".x"], form[button.group(1) + ".y"] = "5", "5"
    else:
        value = re.search(r'value="([^"]*)"', button.group(0))
        form[button.group(1)] = _html.unescape(value.group(1)) if value else ""
    r = s.post(url, data=form, timeout=900)
    r.raise_for_status()
    if "csv" not in r.headers.get("content-type", ""):
        raise RuntimeError("Query Center did not return CSV")
    return r.content


def ama_supply_demand() -> Path:
    """ADWR AMA Annual Supply and Demand dashboard source data, all AMAs, 1985 on."""
    path = RAW / "adwr_ama_supply_demand.csv"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_query_center_csv(AMA_SUPPLY_DEMAND_QUERY))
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
    for fn in (gwsi, subbasins, rivers, washes, usgs_levels, adwr_tucson_model,
               ama_supply_demand):
        print(fn.__name__, fn())
