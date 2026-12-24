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


USF_URL = ("https://services.arcgis.com/C34zQ7veRS0V1t04/arcgis/rest/services/"
           "RechargeUSF_2024/FeatureServer/0/query")


def recharge_facilities() -> Path:
    """ADWR underground storage facility outlines (2024) in the Tucson area."""
    path = RAW / "adwr_usf_tucson.geojson"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        w, s_, e, n = TUCSON_BBOX
        r = _get(USF_URL, params={
            "where": "1=1", "geometry": f"{w},{s_},{e},{n}",
            "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
            "outFields": "PROGRAM,CERTIFICATE,NAME,STATUS,WATER_TYPE,PERMITTED_VOLUME",
            "f": "geojson"})
        path.write_text(r.text)
    return path


# ADWR Recharge Dashboard (public Power BI report on azwater.gov/node/501). The
# report reads one table; it is pulled whole through the report's public query
# endpoint, the same request the page makes. Use approved by the user 2026-12-06.
RECHARGE_PBI_HOST = "https://wabi-us-gov-iowa-api.analysis.usgovcloudapi.net"
RECHARGE_PBI_KEY = "bd465ed6-9051-451e-a007-12628bdf00df"
RECHARGE_PBI_MODEL = 379260
RECHARGE_PBI_TABLE = "fact Recharge_Summary_Ora_View"
RECHARGE_PBI_COLUMNS = ("YEAR", "BASIN_CODE", "CATEGORY", "DW_WATER_TYPE", "RECHARGE_METHOD",
                        "DW_RECHARGE_ELEMENT", "DATA_SOURCE")


def _decode_dsr(result: dict) -> list[list]:
    """Rows from a Power BI querydata result (dictionary coded, repeats elided)."""
    ds = result["dsr"]["DS"][0]
    if ds.get("RT"):
        raise RuntimeError("Power BI returned a partial result; raise the window count")
    dicts = ds.get("ValueDicts", {})
    rows = ds["PH"][0]["DM0"]
    schema = rows[0]["S"]
    rows_out, prev = [], [None] * len(schema)
    for row in rows:
        c, rep, nul, k, vals = row.get("C", []), row.get("R", 0), row.get("\u00d8", 0), 0, []
        for i, col in enumerate(schema):
            if rep >> i & 1:
                vals.append(prev[i])
            elif nul >> i & 1:
                vals.append(None)
            else:
                v = c[k]
                k += 1
                if col.get("DN") and isinstance(v, int):
                    v = dicts[col["DN"]][v]
                vals.append(v)
        prev = vals
        rows_out.append(vals)
    return rows_out


def recharge_dashboard() -> Path:
    """ADWR recharge accounting by AMA, year, facility type, water type and element."""
    import csv

    path = RAW / "adwr_recharge_dashboard.csv"
    if path.exists():
        return path
    RAW.mkdir(parents=True, exist_ok=True)
    ref = {"SourceRef": {"Source": "f"}}
    sel = [{"Column": {"Expression": ref, "Property": c}, "Name": c} for c in RECHARGE_PBI_COLUMNS]
    sel.append({"Aggregation": {"Expression": {"Column": {"Expression": ref, "Property": "QUANTITY"}},
                                "Function": 0}, "Name": "QUANTITY"})
    query = {"Commands": [{"SemanticQueryDataShapeCommand": {
        "Query": {"Version": 2, "From": [{"Name": "f", "Entity": RECHARGE_PBI_TABLE, "Type": 0}],
                  "Select": sel},
        "Binding": {"Primary": {"Groupings": [{"Projections": list(range(len(sel)))}]},
                    "DataReduction": {"DataVolume": 6, "Primary": {"Window": {"Count": 30000}}},
                    "Version": 1}}}]}
    body = {"version": "1.0.0", "queries": [{"Query": query, "QueryId": ""}],
            "cancelQueries": [], "modelId": RECHARGE_PBI_MODEL}
    r = requests.post(f"{RECHARGE_PBI_HOST}/public/reports/querydata?synchronous=true", json=body,
                      headers={**UA, "X-PowerBI-ResourceKey": RECHARGE_PBI_KEY}, timeout=300)
    r.raise_for_status()
    rows = _decode_dsr(r.json()["results"][0]["result"]["data"])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*RECHARGE_PBI_COLUMNS, "QUANTITY"])
        w.writerows(rows)
    return path


CAP_LIBRARY = "https://library.cap-az.com/documents/departments/water-operations/"


def cap_monthly_reports(years=range(2015, 2019)) -> Path:
    """CAP monthly delivery reports, which name the recharge facility in 2015 to 2018."""
    d = RAW / "cap"
    d.mkdir(parents=True, exist_ok=True)
    for y in years:
        p = d / f"monthly_delivery_report_{y}.pdf"
        if not p.exists():
            p.write_bytes(_get(f"{CAP_LIBRARY}monthly-delivery-report-{y}.pdf").content)
    return d


CAP_FACILITY_REPORT_NAMES = {2023: "2023-deliveries-by-recharge-facility.pdf"}


def cap_facility_reports(years=range(2018, 2025)) -> Path:
    """CAP year to date deliveries by recharge facility, 2018 on (one PDF a year)."""
    d = RAW / "cap"
    d.mkdir(parents=True, exist_ok=True)
    for y in years:
        p = d / f"deliveries_by_recharge_facility_{y}.pdf"
        if not p.exists():
            name = CAP_FACILITY_REPORT_NAMES.get(y, f"deliveries-by-recharge-facility-{y}.pdf")
            p.write_bytes(_get(CAP_LIBRARY + name).content)
    return d


def prism_zones() -> Path:
    """PRISM monthly zone means 1895 to 2024, computed on Earth Engine."""
    from pipeline import climate

    path = RAW / "prism_zone_monthly.csv"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        climate.prism_zone_monthly().to_csv(path, index=False)
    return path


def prism_station() -> Path:
    """PRISM monthly values in the 4 km cell holding the Tucson airport station."""
    from pipeline import climate

    path = RAW / "prism_tucson_airport_monthly.csv"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        climate.prism_point_monthly().to_csv(path, index=False)
    return path


def ghcn_station() -> Path:
    """GHCN Daily at Tucson International Airport (USW00023160), metric units."""
    from pipeline import climate

    path = RAW / "ghcn_USW00023160_daily.csv"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        r = _get(climate.NCEI_URL, params={
            "dataset": "daily-summaries", "stations": climate.STATION_ID,
            "dataTypes": "PRCP,TMAX,TMIN", "startDate": "1946-01-01", "endDate": "2024-12-31",
            "units": "metric", "format": "csv"})
        path.write_text(r.text)
    return path


SB_FILE = "https://www.sciencebase.gov/catalog/file/get/"
GRAVITY_FILES = {
    "g2016_2019.csv": SB_FILE + "5d2e0d7ae4b038fabe22db38?f=__disk__db%2F34%2F09%2F"
                      "db3409bbf69153832872c41590dd9d3d0b6c59f3",
    "g2021.csv": SB_FILE + "60c7aadbd34e86b9389b2436?f=__disk__79%2F88%2F22%2F"
                 "798822672a4efb476f68dc2baeda2525a86e4d9b",
    "heritage_2019_2024.csv": SB_FILE + "62a3804bd34ec53d2770bd9b?f=__disk__07%2Fc5%2F73%2F"
                              "07c5736ae5e09522ee70c67661dbfab5f30113ad",
    "sir20185154.pdf": "https://pubs.usgs.gov/sir/2018/5154/sir20185154.pdf",
    "sir20075275.pdf": "https://pubs.usgs.gov/sir/2007/5275/sir2007-5275.pdf",
}


STREAM_GAGES = {"09486500": "Santa Cruz River at Cortaro",
                "09486520": "Santa Cruz River at Trico Road near Marana"}


def usgs_streamflow() -> Path:
    """Daily mean discharge (cubic feet per second) at the Santa Cruz gages below
    the Tucson treatment plant outfalls, 1940 to 2025, USGS NWIS daily values."""
    p = RAW / "usgs_streamflow" / "dv.rdb"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_get("https://waterservices.usgs.gov/nwis/dv/", params={
            "format": "rdb", "sites": ",".join(STREAM_GAGES), "parameterCd": "00060",
            "statCd": "00003", "startDT": "1940-01-01", "endDT": "2025-12-31"}).content)
    return p


def usgs_gravity() -> Path:
    """USGS repeat gravity station tables and the two storage change reports."""
    import subprocess

    d = RAW / "usgs_gravity"
    d.mkdir(parents=True, exist_ok=True)
    for name, url in GRAVITY_FILES.items():
        if not (d / name).exists():
            (d / name).write_bytes(_get(url).content)
    for pdf, txt in (("sir20185154.pdf", "sir2018.txt"), ("sir20075275.pdf", "sir2007.txt")):
        if not (d / txt).exists():
            subprocess.run(["pdftotext", "-layout", str(d / pdf), str(d / txt)], check=True)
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
               ama_supply_demand, recharge_facilities,
               recharge_dashboard, cap_monthly_reports, cap_facility_reports,
               ghcn_station, prism_station, prism_zones, usgs_gravity, usgs_streamflow):
        print(fn.__name__, fn())


ADWR_EFFLUENT_XLS = RAW / "adwr_effluent" / "Effluent 1989-2008.xls"


ADWR_CLEARWATER_XLSX = RAW / "adwr_recharge_prr" / "120726Hansen_2011-2024_CAVSARP_SAVSARP.xlsx"


def adwr_clearwater() -> Path:
    """Storage and recovery at CAVSARP and SAVSARP by storage permit, 2011 to
    2024, sent by ADWR on December 16, 2026 for public records request
    120726Hansen. Not downloadable: place the workbook ADWR sent at this path."""
    if not ADWR_CLEARWATER_XLSX.exists():
        raise FileNotFoundError(f"put ADWR's CAVSARP and SAVSARP workbook at {ADWR_CLEARWATER_XLSX}")
    return ADWR_CLEARWATER_XLSX


ADWR_TW_WELLS_XLSX = RAW / "adwr_withdrawals_prr" / "120726Hansen2_tucson_water_wells_2007-2025.xlsx"


def adwr_tucson_water_wells() -> Path:
    """Tucson Water's reported pumping by well, 2007 to 2025, sent by ADWR on
    December 23, 2026 for public records request 120726Hansen(2). Not
    downloadable: place the workbook ADWR sent at this path."""
    if not ADWR_TW_WELLS_XLSX.exists():
        raise FileNotFoundError(f"put ADWR's Tucson Water well workbook at {ADWR_TW_WELLS_XLSX}")
    return ADWR_TW_WELLS_XLSX


def adwr_effluent() -> Path:
    """Daily effluent discharge at the Ina Road and Roger Road plants, 1989 to
    2008, sent by ADWR on December 8, 2026. Not downloadable: place the file
    ADWR sent at this path."""
    if not ADWR_EFFLUENT_XLS.exists():
        raise FileNotFoundError(f"put ADWR's effluent workbook at {ADWR_EFFLUENT_XLS}")
    return ADWR_EFFLUENT_XLS
