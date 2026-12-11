"""Wildfire development data: cities, 2 km cells, fires, housing and climate (results, sec:firecities).

Cities come from pipeline/fire_cities.py. Fires of sealed cities are read only
with sealed=True, which only the final check passes.

- areas(groups): fire area (urban area plus 10 km) per city in EPSG:5070.
- cells(): 2 km grid cells (EPSG:5070, aligned to multiples of 2,000 m),
  clipped to each fire area, with area in km2.
- fires(sealed): FPA FOD fires of at least 10 acres in the fire areas,
  1992 to 2024, with cell and coordinates.
- housing(): housing units per cell in 1990, 2000, 2010 and 2020 from SILVIS
  blocks by block center, split into blocks classed interface or intermix
  (wui) and all other blocks (other).
- pull_cells(): per cell, the share of Annual NLCD 2019 wildland vegetation
  (classes 41, 42, 43, 52, 71), the share inside the RESOLVE 2017 Sonoran,
  Mojave or Chihuahuan desert ecoregions and mean elevation (SRTM), by Earth Engine.
- pull_climate(): per city and year, gridMET over the fire area: previous
  November to April precipitation (mm), April to July mean Energy Release
  Component, vapor pressure deficit (kPa) and mean temperature (C).

Writes data/raw/v5/wildfire/dev/*.csv (gitignored).

Run: python -I pipeline/fire_dev_data.py
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box, mapping, shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import fire_cities as C  # noqa: E402
from pipeline import fire_data as F  # noqa: E402

DEV = F.RAW / "dev"
CELL_M = 2000
STATES = ("AZ", "CA", "NV", "NM", "UT")
OPEN_GROUPS = ("design", "development")
NLCD_WILD = [41, 42, 43, 52, 71]


def areas(groups=OPEN_GROUPS) -> dict:
    out = {}
    for r in C.load():
        if r["group"] in groups:
            g = F._project(shape(r["geometry"]), F.TO_ALBERS).buffer(F.BAND_M)
            out[r["name"]] = g
    return out


def cells(groups=OPEN_GROUPS + ("sealed",)) -> pd.DataFrame:
    rows = []
    for city, g in areas(groups).items():
        minx, miny, maxx, maxy = g.bounds
        shapely.prepare(g)
        for ix in range(int(minx // CELL_M), int(maxx // CELL_M) + 1):
            for iy in range(int(miny // CELL_M), int(maxy // CELL_M) + 1):
                b = box(ix * CELL_M, iy * CELL_M, (ix + 1) * CELL_M, (iy + 1) * CELL_M)
                if not g.intersects(b):
                    continue
                c = b if g.contains(b) else g.intersection(b)
                if c.area < 1.0:
                    continue
                rows.append({"city": city, "ix": ix, "iy": iy, "km2": c.area / 1e6, "geom": c})
    return pd.DataFrame(rows)


def _cell_of(cl: pd.DataFrame, x: np.ndarray, y: np.ndarray, city_geoms: dict) -> list:
    """(city, ix, iy) for points, or None outside every fire area."""
    keys = set(zip(cl.city, cl.ix, cl.iy))
    by_xy = {}
    for k in keys:
        by_xy.setdefault((k[1], k[2]), []).append(k[0])
    out = []
    for xi, yi in zip(x, y):
        ix, iy = int(xi // CELL_M), int(yi // CELL_M)
        hit = None
        for city in by_xy.get((ix, iy), []):
            if shapely.contains_xy(city_geoms[city], xi, yi):
                hit = (city, ix, iy)
                break
        out.append(hit)
    return out


def fires(sealed: bool = False) -> pd.DataFrame:
    groups = ("sealed",) if sealed else OPEN_GROUPS
    a = areas(groups)
    for g in a.values():
        shapely.prepare(g)
    cl = cells(groups)
    con = sqlite3.connect(f"file:{F.SQLITE}?mode=ro", uri=True)
    q = ("select FIRE_YEAR, FIRE_SIZE, LATITUDE, LONGITUDE, SOURCE_SYSTEM_TYPE, DISCOVERY_DOY from Fires "
         "where FIRE_SIZE >= ? and STATE in (%s)" % ",".join("?" * len(STATES)))
    d = pd.DataFrame(con.execute(q, (F.MIN_ACRES, *STATES)).fetchall(),
                     columns=["year", "acres", "lat", "lon", "source", "doy"])
    con.close()
    d["x"], d["y"] = F.TO_ALBERS.transform(d.lon.values, d.lat.values)
    hit = _cell_of(cl, d.x.values, d.y.values, a)
    d["city"] = [h[0] if h else None for h in hit]
    d["ix"] = [h[1] if h else None for h in hit]
    d["iy"] = [h[2] if h else None for h in hit]
    d = d.dropna(subset=["city"]).drop(columns=["lat", "lon"])
    d.to_csv(DEV / ("fires_sealed.csv" if sealed else "fires.csv"), index=False)
    return d


def housing() -> pd.DataFrame:
    from osgeo import ogr
    ogr.UseExceptions()
    a = areas(OPEN_GROUPS + ("sealed",))
    for g in a.values():
        shapely.prepare(g)
    cl = cells()
    tot = {}
    for s in STATES:
        ds = ogr.Open(str(F.SILVIS / s / f"{s}_wui_block_1990_2020_change_v4.gdb"))
        layer = ds.GetLayer()
        xs, ys, vals = [], [], []
        for feat in layer:
            c = feat.GetGeometryRef().Centroid()
            xs.append(c.GetX())
            ys.append(c.GetY())
            vals.append([(feat.GetField(f"WUICLASS{d}") or "").endswith(F.WUI_CLASSES) for d in F.DECADES]
                        + [feat.GetField(f"HU{d}") or 0 for d in F.DECADES])
        hit = _cell_of(cl, np.array(xs), np.array(ys), a)
        for h, v in zip(hit, vals):
            if h is None:
                continue
            t = tot.setdefault(h, np.zeros(8))
            for i in range(4):
                t[i if v[i] else 4 + i] += v[4 + i]
        print(s, len(xs), "blocks")
    rows = [{"city": k[0], "ix": k[1], "iy": k[2],
             **{f"wui{d}": v[i] for i, d in enumerate(F.DECADES)},
             **{f"other{d}": v[4 + i] for i, d in enumerate(F.DECADES)}} for k, v in tot.items()]
    h = pd.DataFrame(rows)
    h.to_csv(DEV / "cell_housing.csv", index=False)
    return h


def pull_cells() -> pd.DataFrame:
    import ee
    ee.Initialize(project="edge-of-the-dessert")
    cl = cells()
    nlcd = (ee.ImageCollection(F.NLCD).filter(ee.Filter.calendarRange(2019, 2019, "year")).first().select("b1"))
    wild = nlcd.remap(NLCD_WILD, [1] * len(NLCD_WILD), 0).rename("wild")
    eco = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").filter(ee.Filter.inList("ECO_NAME", C.DESERTS))
    desert = ee.Image(0).paint(eco, 1).rename("desert")
    elev = ee.Image("USGS/SRTMGL1_003").rename("elev")
    img = wild.addBands(desert).addBands(elev)
    out = []
    for city, g in cl.groupby("city"):
        recs = []
        for i in range(0, len(g), 400):
            part = g.iloc[i:i + 400]
            fc = ee.FeatureCollection([
                ee.Feature(ee.Geometry(mapping(F._project(geom, F.TO_LONLAT))), {"ix": int(ix), "iy": int(iy)})
                for geom, ix, iy in zip(part.geom, part.ix, part.iy)])
            r = img.reduceRegions(fc, ee.Reducer.mean(), 30).getInfo()
            recs += [{"city": city, "ix": f["properties"]["ix"], "iy": f["properties"]["iy"],
                      "wild": f["properties"].get("wild"), "desert": f["properties"].get("desert"),
                      "elev": f["properties"].get("elev")} for f in r["features"]]
        out += recs
        print(city, len(recs))
    d = pd.DataFrame(out)
    d.to_csv(DEV / "cell_land.csv", index=False)
    return d


def pull_climate() -> pd.DataFrame:
    import ee
    ee.Initialize(project="edge-of-the-dessert")
    gm = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET")
    rows = []
    for city, g in areas(OPEN_GROUPS + ("sealed",)).items():
        geom = ee.Geometry(mapping(F._project(g.simplify(30), F.TO_LONLAT)))
        for year in F.YEARS:
            w = gm.filterDate(f"{year - 1}-11-01", f"{year}-05-01").select("pr").sum()
            s = gm.filterDate(f"{year}-04-01", f"{year}-08-01")
            t = s.map(lambda i: i.select("tmmx").add(i.select("tmmn")).divide(2).subtract(273.15).rename("t")).mean()
            img = w.rename("winter_pr").addBands(s.select(["erc", "vpd"]).mean()).addBands(t)
            r = img.reduceRegion(ee.Reducer.mean(), geom, 4000, maxPixels=1e9).getInfo()
            rows.append({"city": city, "year": year, **r})
        print(city)
    d = pd.DataFrame(rows)
    d.to_csv(DEV / "climate.csv", index=False)
    return d


if __name__ == "__main__":
    DEV.mkdir(exist_ok=True)
    cl = cells()
    cl.drop(columns="geom").to_csv(DEV / "cells.csv", index=False)
    print(cl.groupby("city").size())
    print(len(fires()), "fires (design and development cities)")
    housing()
    pull_climate()
    pull_cells()


LAND_GROUPS = {"developed_open": [21], "developed": [22, 23, 24], "barren": [31], "forest": [41, 42, 43],
               "shrub": [52], "grass": [71], "crops": [81, 82], "wetland": [90, 95], "water": [11, 12]}


def pull_land_classes() -> pd.DataFrame:
    """Per cell, the share of each Annual NLCD 2019 land cover group."""
    import ee
    ee.Initialize(project="edge-of-the-dessert")
    cl = cells()
    nlcd = ee.ImageCollection(F.NLCD).filter(ee.Filter.calendarRange(2019, 2019, "year")).first().select("b1")
    bands = [nlcd.remap(v, [1] * len(v), 0).rename(k) for k, v in LAND_GROUPS.items()]
    img = ee.Image.cat(bands)
    out = []
    for city, g in cl.groupby("city"):
        for i in range(0, len(g), 400):
            part = g.iloc[i:i + 400]
            fc = ee.FeatureCollection([
                ee.Feature(ee.Geometry(mapping(F._project(geom, F.TO_LONLAT))), {"ix": int(ix), "iy": int(iy)})
                for geom, ix, iy in zip(part.geom, part.ix, part.iy)])
            r = img.reduceRegions(fc, ee.Reducer.mean(), 30).getInfo()
            out += [{"city": city, "ix": f["properties"]["ix"], "iy": f["properties"]["iy"],
                     **{k: f["properties"].get(k) for k in LAND_GROUPS}} for f in r["features"]]
        print(city)
    d = pd.DataFrame(out)
    d.to_csv(DEV / "cell_classes.csv", index=False)
    return d
