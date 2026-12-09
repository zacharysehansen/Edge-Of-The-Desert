"""ADWR's well registry (Wells 55) for the Tucson AMA (ticket 13).

    python -m pipeline.wells55          # download, then print counts per zone

The registry is read from ADWR's own ArcGIS Online feature service (owner
Arizona Department of Water Resources, item 749dda092fc346b7a009d6916b9ad07e).
ADWR's azwater.gov and gisweb3 servers refuse automated requests, so the
online copy is used. Only the fields the wells at risk count needs are kept:
no owner names or addresses are downloaded.

Well depth and water level in the registry are reported by the driller or the
owner on the registration and completion forms and are not checked by ADWR.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from pipeline import zones
from pipeline.paths import RAW

SERVICE = ("https://services.arcgis.com/C34zQ7veRS0V1t04/arcgis/rest/services/"
           "Well_Registry_2024/FeatureServer/0/query")
ITEM = "749dda092fc346b7a009d6916b9ad07e"
FIELDS = ("REGISTRY_ID", "WELLTYPE", "WELL_TYPE_GROUP", "APPROVED", "INSTALLED",
          "APPLICATION_DATE", "WELL_DEPTH", "WATER_LEVEL", "CASING_DEPTH",
          "CASING_DIAMETER", "PUMP_TYPE", "WELL_CANCELLED", "SUBBASIN_NAME",
          "WATER_USE", "SITE_USE")
WHERE = "AMA = 'TUCSON AMA'"
OUT = RAW / "wells55" / "tucson_ama.json"
PAGE = 2000


def _get(params: dict) -> dict:
    url = SERVICE + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def fetch(out=OUT) -> int:
    n = _get({"where": WHERE, "returnCountOnly": "true", "f": "json"})["count"]
    feats = []
    for off in range(0, n, PAGE):
        d = _get({"where": WHERE, "outFields": ",".join(FIELDS), "outSR": 4326,
                  "orderByFields": "OBJECTID", "resultOffset": off,
                  "resultRecordCount": PAGE, "returnGeometry": "true", "f": "json"})
        feats += d["features"]
    if len(feats) != n:
        raise RuntimeError(f"expected {n} wells, got {len(feats)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"service": SERVICE, "item": ITEM, "where": WHERE,
                               "features": feats}))
    return n


def _date(ms):
    """Epoch milliseconds to dates; ADWR's form errors (years past 2100) become missing."""
    ms = pd.to_numeric(ms, errors="coerce")
    ms = ms.where((ms > -2.2e12) & (ms < 4.1e12))     # 1900 to 2100
    return pd.to_datetime(ms, unit="ms")


def load(path=OUT) -> pd.DataFrame:
    """One row per registered well, with lon, lat and the model zone ('' outside)."""
    raw = json.loads(path.read_text())["features"]
    t = pd.DataFrame([f["attributes"] | {"lon": (f.get("geometry") or {}).get("x"),
                                         "lat": (f.get("geometry") or {}).get("y")}
                      for f in raw])
    for c in ("APPROVED", "INSTALLED", "APPLICATION_DATE"):
        t[c] = _date(t[c])
    t = t.rename(columns=str.lower)
    ok = t.lon.notna() & t.lat.notna()
    t["zone"] = ""
    t.loc[ok, "zone"] = zones.assign(t.lon[ok].values, t.lat[ok].values, zones.load())
    return t


if __name__ == "__main__":
    if not OUT.exists():
        print("wells", fetch())
    t = load()
    print(t.groupby(["zone", "well_type_group"]).size().unstack(fill_value=0))
    print(t.groupby("zone").well_depth.describe())
    print("cancelled", t.well_cancelled.value_counts(dropna=False).to_dict())
    print("installed present", t.installed.notna().mean().round(3),
          "approved present", t.approved.notna().mean().round(3))
    print("depth missing or 0", (t.well_depth.fillna(0) <= 0).mean().round(3))
    print(np.percentile(t.installed.dropna().dt.year, [1, 50, 99]))
