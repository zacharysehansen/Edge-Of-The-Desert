"""Wildfire inputs per city and year (methodology, "Wildfire, fixed before fitting").

- areas(): each city's 2020 Census urban area with a 10 km band around it, in
  EPSG:5070 (NAD83 Conus Albers, the SILVIS projection), and its area.
- fires(): FPA FOD 7th edition fires of at least 10 acres whose point of origin
  lies in a fire area, 1992 to 2024. Writes fires_counted.csv.
- housing(): housing units in SILVIS 2020 v4 census blocks classed interface or
  intermix in 1990, 2000, 2010 and 2020, counting a block whose center lies in
  the fire area. Writes wui_housing.csv.
- pull(): Earth Engine. gridMET mean daily vapor pressure deficit (kPa) and
  mean daily temperature (C) from April to July over each fire area, 1992 to
  2024, and the Annual NLCD grassland and herbaceous (class 71) area in
  Tucson's fire area, 2020 to 2024. Writes gridmet.csv and grass.csv.

Downloads (in data/raw/v5/wildfire, gitignored):
https://www.fs.usda.gov/rds/archive/products/RDS-2013-0009.7/RDS-2013-0009.7_Data_Format4_SQLITE.zip
https://geoserver.silvis.forest.wisc.edu/geodata/wui_change_2020_v4/zip/fgdb/{AZ,NV,NM,TX}_wui_block_1990_2020_change_v4_fgdb.zip

Run: python -I pipeline/fire_data.py
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import urban_areas  # noqa: E402

RAW = ROOT / "data" / "raw" / "v5" / "wildfire"
SQLITE = RAW / "fpa_fod" / "data" / "Data" / "FPA_FOD_20260615.sqlite"
SILVIS = RAW / "silvis"
FIRES_CSV = RAW / "fires_counted.csv"
HOUSING_CSV = RAW / "wui_housing.csv"
GRIDMET_CSV = RAW / "gridmet.csv"
GRASS_CSV = RAW / "grass.csv"
BAND_M = 10_000
MIN_ACRES = 10.0
YEARS = range(1992, 2025)
DECADES = (1990, 2000, 2010, 2020)
STATES = ("AZ", "NV", "NM", "TX")
WUI_CLASSES = ("_Interface", "_Intermix")
NLCD = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"

TO_ALBERS = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
TO_LONLAT = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)


def _project(geom, tr):
    return shapely.transform(geom, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))


def areas() -> dict:
    """{city: (polygon in EPSG:5070, km2)} for the urban area plus a 10 km band."""
    out = {}
    for f in urban_areas.load()["features"]:
        g = _project(shape(f["geometry"]), TO_ALBERS).buffer(BAND_M)
        out[f["properties"]["city"]] = (g, g.area / 1e6)
    return out


def fires() -> list[dict]:
    a = areas()
    con = sqlite3.connect(f"file:{SQLITE}?mode=ro", uri=True)
    q = ("select FIRE_YEAR, FIRE_SIZE, LATITUDE, LONGITUDE, SOURCE_SYSTEM_TYPE, FIRE_NAME, STATE "
         "from Fires where FIRE_SIZE >= ? and STATE in (%s)" % ",".join("?" * len(STATES)))
    rows = con.execute(q, (MIN_ACRES, *STATES)).fetchall()
    con.close()
    year, size, lat, lon, src, name, st = zip(*rows)
    x, y = TO_ALBERS.transform(np.array(lon), np.array(lat))
    pts = shapely.points(x, y)
    out = []
    for city, (g, _) in a.items():
        shapely.prepare(g)
        for i in np.flatnonzero(shapely.contains(g, pts)):
            out.append({"city": city, "year": year[i], "acres": size[i], "source": src[i],
                        "name": name[i] or "", "state": st[i]})
    with open(FIRES_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: (r["city"], r["year"])))
    return out


def housing() -> list[dict]:
    from osgeo import ogr
    ogr.UseExceptions()
    a = areas()
    totals = {c: {d: 0 for d in DECADES} for c in a}
    for s in STATES:
        ds = ogr.Open(str(SILVIS / s / f"{s}_wui_block_1990_2020_change_v4.gdb"))
        layer = ds.GetLayer()
        # one full pass: the spatial indexes of some state files return no features
        for g, _ in a.values():
            shapely.prepare(g)
        for feat in layer:
            c = feat.GetGeometryRef().Centroid()
            x, y = c.GetX(), c.GetY()
            for city, (g, _) in a.items():
                minx, miny, maxx, maxy = g.bounds
                if not (minx <= x <= maxx and miny <= y <= maxy) or not shapely.contains_xy(g, x, y):
                    continue
                for d in DECADES:
                    if (feat.GetField(f"WUICLASS{d}") or "").endswith(WUI_CLASSES):
                        totals[city][d] += feat.GetField(f"HU{d}") or 0
    out = [{"city": c, "km2": round(a[c][1], 1), **{f"hu{d}": v[d] for d in DECADES}} for c, v in totals.items()]
    with open(HOUSING_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


def _ee_geom(g):
    import ee
    return ee.Geometry(mapping(_project(g.simplify(30), TO_LONLAT)))


def pull() -> None:
    import ee
    ee.Initialize(project="edge-of-the-dessert")
    a = areas()
    rows = []
    gm = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET")
    for city, (g, _) in a.items():
        geom = _ee_geom(g)
        for year in YEARS:
            c = gm.filterDate(f"{year}-04-01", f"{year}-08-01")
            img = c.select("vpd").mean().addBands(
                c.map(lambda i: i.select("tmmx").add(i.select("tmmn")).divide(2).subtract(273.15).rename("t"))
                 .mean())
            r = img.reduceRegion(ee.Reducer.mean(), geom, 4000, maxPixels=1e9).getInfo()
            rows.append({"city": city, "year": year, "vpd_kpa": r["vpd"], "temp_c": r["t"],
                         "days": c.size().getInfo()})
            print(city, year, r)
    with open(GRIDMET_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    geom = _ee_geom(a["Tucson"][0])
    lc = ee.ImageCollection(NLCD)
    grass = []
    for year in range(2020, 2025):
        img = lc.filter(ee.Filter.calendarRange(year, year, "year")).first().select("b1")
        r = img.eq(71).multiply(ee.Image.pixelArea()).reduceRegion(
            ee.Reducer.sum(), geom, 30, maxPixels=1e10).getInfo()
        grass.append({"year": year, "grass_km2": r["b1"] / 1e6})
        print(year, grass[-1])
    with open(GRASS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["year", "grass_km2"])
        w.writeheader()
        w.writerows(grass)


if __name__ == "__main__":
    print(len(fires()), "fires")
    print(json.dumps(housing(), indent=1))
    pull()


ERC_CSV = RAW / "erc.csv"


def pull_erc() -> None:
    """gridMET mean daily Energy Release Component, April to July, over each fire area, 1992 to 2024."""
    import ee
    ee.Initialize(project="edge-of-the-dessert")
    gm = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET").select("erc")
    rows = []
    for city, (g, _) in areas().items():
        geom = _ee_geom(g)
        for year in YEARS:
            r = gm.filterDate(f"{year}-04-01", f"{year}-08-01").mean().reduceRegion(
                ee.Reducer.mean(), geom, 4000, maxPixels=1e9).getInfo()
            rows.append({"city": city, "year": year, "erc": r["erc"]})
    with open(ERC_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["city", "year", "erc"])
        w.writeheader()
        w.writerows(rows)
