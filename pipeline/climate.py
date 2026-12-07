"""Historical climate per zone and season, 1895 to 2024 (ticket 04).

Source: PRISM monthly 4 km grids (Earth Engine collection PRISM_COLLECTION),
averaged over each zone polygon with area weighting, on Earth Engine's side.
Checked against the GHCN Daily record at Tucson International Airport.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import seasons
from pipeline.paths import ZONES_FILE

PRISM_COLLECTION = "OREGONSTATE/PRISM/ANm"
EE_PROJECT = "edge-of-the-dessert"
BANDS = ("ppt", "tmean", "tmax", "vpdmax")
STATION_ID = "USW00023160"
STATION_LONLAT = (-110.9552, 32.1313)  # GHCN station list
NCEI_URL = "https://www.ncei.noaa.gov/access/services/data/v1"


def _ee():
    import ee

    ee.Initialize(project=EE_PROJECT)
    return ee


def prism_zone_monthly(start=1895, end=2024, zones_file: Path = ZONES_FILE) -> pd.DataFrame:
    """Area weighted zone means of PRISM monthly bands: year, month, zone, bands."""
    ee = _ee()
    feats = [ee.Feature(ee.Geometry(f["geometry"]), {"zone": f["properties"]["zone"]})
             for f in json.loads(Path(zones_file).read_text())["features"]]
    fc = ee.FeatureCollection(feats)
    col = ee.ImageCollection(PRISM_COLLECTION).select(list(BANDS))
    scale = col.first().select("ppt").projection().nominalScale()
    rows = []
    for y0 in range(start, end + 1, 10):
        y1 = min(y0 + 9, end)
        sub = col.filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01")

        def per_image(img):
            d = ee.Date(img.get("system:time_start"))
            red = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale)
            return red.map(lambda f: f.set({"year": d.get("year"), "month": d.get("month")}))

        out = ee.FeatureCollection(sub.map(per_image)).flatten()
        for f in out.getInfo()["features"]:
            rows.append(f["properties"])
    df = pd.DataFrame(rows)[["year", "month", "zone", *BANDS]]
    return df.sort_values(["zone", "year", "month"]).reset_index(drop=True)


def prism_point_monthly(lonlat=STATION_LONLAT, start=1946, end=2024) -> pd.DataFrame:
    """PRISM monthly bands at one point (the 4 km cell holding it)."""
    ee = _ee()
    pt = ee.Geometry.Point(list(lonlat))
    col = (ee.ImageCollection(PRISM_COLLECTION).select(["ppt", "tmean"])
           .filterDate(f"{start}-01-01", f"{end + 1}-01-01"))
    scale = col.first().select("ppt").projection().nominalScale()

    def f(img):
        d = ee.Date(img.get("system:time_start"))
        v = img.reduceRegion(ee.Reducer.first(), pt, scale)
        return ee.Feature(None, v).set({"year": d.get("year"), "month": d.get("month")})

    feats = ee.FeatureCollection(col.map(f)).getInfo()["features"]
    return pd.DataFrame([x["properties"] for x in feats])[["year", "month", "ppt", "tmean"]]


def ghcn_monthly(csv_text: str) -> pd.DataFrame:
    """Monthly totals and means from NCEI daily CSV (PRCP mm, TMAX and TMIN deg C).

    A month counts only if it has at least 25 days of each element.
    """
    d = pd.read_csv(io.StringIO(csv_text), parse_dates=["DATE"])
    d["year"], d["month"] = d.DATE.dt.year, d.DATE.dt.month
    d["tmean"] = (d.TMAX + d.TMIN) / 2
    g = d.groupby(["year", "month"])
    m = pd.DataFrame({"ppt": g.PRCP.sum(min_count=1), "tmean": g.tmean.mean(),
                      "n_prcp": g.PRCP.count(), "n_temp": g.tmean.count()}).reset_index()
    m.loc[m.n_prcp < 25, "ppt"] = np.nan
    m.loc[m.n_temp < 25, "tmean"] = np.nan
    return m.drop(columns=["n_prcp", "n_temp"])


def seasonal(monthly: pd.DataFrame, by=("zone",)) -> pd.DataFrame:
    """Winter and summer precipitation totals (mm) and temperature means (deg C).

    A season is kept only when all six of its months are present, so the first
    model year (whose winter starts in the previous November) is dropped.
    """
    m = monthly.assign(model_year=seasons.model_year(monthly.year, monthly.month),
                       season=seasons.season(monthly.month))
    keys = [*by, "model_year", "season"]
    agg = {"ppt": ("ppt", "sum"), "n": ("ppt", "count")}
    for b in ("tmean", "tmax", "vpdmax"):
        if b in m:
            agg[b] = (b, "mean")
    s = m.groupby(keys).agg(**agg).reset_index()
    s = s[s.n == 6].drop(columns="n")
    wide = s.pivot_table(index=[*by, "model_year"], columns="season",
                         values=[c for c in s.columns if c not in (*keys,)])
    wide.columns = [f"{season}_{var}" for var, season in wide.columns]
    return wide.reset_index().dropna()


def driest_window(seasonal_df: pd.DataFrame, length: int, start=1940, end=1970) -> tuple[int, int, float]:
    """Driest run of `length` model years (mean of winter plus summer precipitation
    over the zones) that starts between `start` and `end`."""
    tot = (seasonal_df.assign(p=seasonal_df.winter_ppt + seasonal_df.summer_ppt)
           .groupby("model_year").p.mean())
    roll = tot.rolling(length).mean()
    roll.index = roll.index - length + 1  # index by first year
    cand = roll.loc[start:end].dropna()
    y0 = int(cand.idxmin())
    return y0, y0 + length - 1, float(cand.min())
