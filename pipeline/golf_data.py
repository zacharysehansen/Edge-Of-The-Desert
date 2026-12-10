"""Golf courses in Tucson's urban area and their summer greenness (golf rule, 2026-12-10).

Rules are in the methodology ("Golf courses, fixed before building").

- courses(): OpenStreetMap leisure=golf_course outlines inside the Tucson 2020
  Census urban area, clipped to it. The Overpass answer is cached in
  data/raw/v5/golf/osm_golf.json with its data date.
- pull(): mean May to October NDVI, 2020 to 2024, over the golf outlines, over
  the urban area's Annual NLCD shrub and scrub pixels (class 52), and over its
  developed pixels of medium and high intensity (classes 23 and 24), each class
  from the land cover of the same year. Same Landsat scenes and processing as
  greenness (pipeline/greenness_data.summer_ndvi). Writes golf_ndvi.csv.

Run: python -I pipeline/golf_data.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import requests
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, mapping, shape
import numpy as np
import shapely
from shapely.ops import polygonize, unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import greenness_data as G  # noqa: E402
from pipeline import urban_areas  # noqa: E402

OUT = ROOT / "data" / "raw" / "v5" / "golf"
OSM = OUT / "osm_golf.json"
CSV = OUT / "golf_ndvi.csv"
OVERPASS = "https://overpass-api.de/api/interpreter"
LANDCOVER = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"
YEARS = range(2020, 2025)
SQM_PER_ACRE = 4046.8564224
TO_M = Transformer.from_crs(4326, 5070, always_xy=True)


def tucson():
    f = [f for f in urban_areas.load()["features"] if f["properties"]["city"] == "Tucson"][0]
    return shape(f["geometry"])


def fetch() -> dict:
    if OSM.exists():
        return json.loads(OSM.read_text())
    w, s, e, n = tucson().bounds
    q = (f'[out:json][timeout:120];(way["leisure"="golf_course"]({s},{w},{n},{e});'
         f'relation["leisure"="golf_course"]({s},{w},{n},{e}););out geom;')
    r = requests.post(OVERPASS, data={"data": q}, headers={"User-Agent": "osm-lookup/1.0 (personal use)"},
                      timeout=200)
    r.raise_for_status()
    d = r.json()
    OUT.mkdir(parents=True, exist_ok=True)
    OSM.write_text(json.dumps(d))
    return d


def _element(e: dict):
    if e["type"] == "way":
        pts = [(p["lon"], p["lat"]) for p in e["geometry"]]
        return Polygon(pts) if len(pts) >= 4 and pts[0] == pts[-1] else None
    outer = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
             for m in e["members"] if m["type"] == "way" and m.get("role", "outer") in ("outer", "") and "geometry" in m]
    inner = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
             for m in e["members"] if m["type"] == "way" and m.get("role") == "inner" and "geometry" in m]
    shell = unary_union(list(polygonize(outer))) if outer else None
    if shell is None or shell.is_empty:
        return None
    if inner:
        shell = shell.difference(unary_union(list(polygonize(inner))))
    return shell


def courses() -> tuple[list[dict], object, str]:
    """Each course clipped to the urban area (name, acres), their union, and the OSM data date."""
    d = fetch()
    ua = tucson()
    rows, geoms = [], []
    for e in d["elements"]:
        g = _element(e)
        if g is None or not g.is_valid:
            g = g.buffer(0) if g is not None else None
        if g is None or g.is_empty:
            continue
        g = g.intersection(ua)
        if g.is_empty:
            continue
        geoms.append(g)
        rows.append({"osm": f"{e['type']}/{e['id']}", "name": e.get("tags", {}).get("name", ""),
                     "acres": acres(g)})
    return rows, unary_union(geoms), d["osm3s"]["timestamp_osm_base"]


def acres(geom) -> float:
    return shapely.transform(geom, lambda c: np.column_stack(TO_M.transform(c[:, 0], c[:, 1]))).area / SQM_PER_ACRE


def pull() -> None:
    import ee
    G.init()
    _, golf, _ = courses()
    ua = ee.Geometry(mapping(tucson()))
    golf_ee = ee.Geometry(mapping(golf))
    rows = []
    for y in YEARS:
        img = G.summer_ndvi(ua, y).mean().rename("ndvi")
        lc = (ee.ImageCollection(LANDCOVER).filter(ee.Filter.stringContains("system:index", f"_{y}_"))
              .first().select("b1"))
        kw = dict(scale=30, maxPixels=1e10, tileScale=4)
        out = {"year": y}
        out["golf"] = img.reduceRegion(ee.Reducer.mean(), geometry=golf_ee, **kw).get("ndvi")
        out["desert"] = img.updateMask(lc.eq(52)).reduceRegion(ee.Reducer.mean(), geometry=ua, **kw).get("ndvi")
        out["built"] = (img.updateMask(lc.eq(23).Or(lc.eq(24)))
                        .reduceRegion(ee.Reducer.mean(), geometry=ua, **kw).get("ndvi"))
        out["city"] = img.reduceRegion(ee.Reducer.mean(), geometry=ua, **kw).get("ndvi")
        row = ee.Dictionary(out).getInfo()
        print(row, flush=True)
        rows.append(row)
    with CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, ["year", "golf", "desert", "built", "city"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    rows, golf, date = courses()
    print(len(rows), "courses,", round(acres(golf)), "acres; urban area", round(acres(tucson())), "acres; OSM", date)
    for r in sorted(rows, key=lambda r: -r["acres"]):
        print(f"  {r['acres']:7.1f}  {r['name']}")
    pull()
