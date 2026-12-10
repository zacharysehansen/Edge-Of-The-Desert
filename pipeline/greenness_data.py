"""Greenness inputs per city and year from Earth Engine (methodology, Greenness).

For each of the six 2020 Census urban areas and each year 1986 to 2024:
- ndvi: mean over the area of each 30 m pixel's mean NDVI over clear Landsat
  Collection 2 Level 2 observations from May to October (Landsat 5, 7, 8, 9).
  Clear: QA_PIXEL bits 0 fill, 1 dilated cloud, 3 cloud, 4 cloud shadow,
  5 snow, 7 water all off, and QA_RADSAT zero. Landsat 5 and 7 red and NIR are
  converted to Landsat 8 OLI with the OLS ETM+ to OLI coefficients of Roy et al.
  (2016), Table 2 (Landsat 5 TM treated as ETM+).
- clear_median: median over the area of each pixel's count of clear observations.
- impervious: mean Annual NLCD fractional impervious surface (percent).
- canopy: mean USFS Science tree canopy cover (percent), 1985 to 2023.

Writes data/raw/v5/greenness/city_year.csv. Needs Earth Engine access on the
project edge-of-the-dessert. Rows already in the file are not pulled again.
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import urban_areas  # noqa: E402

OUT = ROOT / "data" / "raw" / "v5" / "greenness"
CSV = OUT / "city_year.csv"
PROJECT = "edge-of-the-dessert"
YEARS = range(1986, 2025)
FIELDS = ["city", "year", "ndvi", "clear_median", "scenes", "impervious", "canopy"]

# Roy et al. (2016) Table 2, OLS, ETM+ to OLI: OLI = intercept + slope * ETM+.
RED = (0.0061, 0.9047)
NIR = (0.0412, 0.8462)
QA_BAD = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 7)

COLLECTIONS = {
    "LANDSAT/LT05/C02/T1_L2": ("SR_B3", "SR_B4", True),
    "LANDSAT/LE07/C02/T1_L2": ("SR_B3", "SR_B4", True),
    "LANDSAT/LC08/C02/T1_L2": ("SR_B4", "SR_B5", False),
    "LANDSAT/LC09/C02/T1_L2": ("SR_B4", "SR_B5", False),
}
IMPERVIOUS = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/FRACTIONAL_IMPERVIOUS_SURFACE"
CANOPY = "USGS/NLCD_RELEASES/2023_REL/TCC/v2023-5"


def init():
    ee.Initialize(project=PROJECT)


def _ndvi(red_band, nir_band, convert):
    def f(img):
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(QA_BAD).eq(0).And(img.select("QA_RADSAT").eq(0))
        red = img.select(red_band).multiply(0.0000275).add(-0.2)
        nir = img.select(nir_band).multiply(0.0000275).add(-0.2)
        if convert:
            red = red.multiply(RED[1]).add(RED[0])
            nir = nir.multiply(NIR[1]).add(NIR[0])
        nd = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
        return nd.updateMask(clear).copyProperties(img, ["system:time_start"])
    return f


def summer_ndvi(geom, year):
    """Collection of clear May to October NDVI images over geom in year."""
    start, end = ee.Date.fromYMD(year, 5, 1), ee.Date.fromYMD(year, 11, 1)
    parts = [ee.ImageCollection(cid).filterBounds(geom).filterDate(start, end).map(_ndvi(*bands))
             for cid, bands in COLLECTIONS.items()]
    col = parts[0]
    for p in parts[1:]:
        col = col.merge(p)
    return col


def city_year(feature, year):
    geom = ee.Geometry(feature["geometry"])
    col = summer_ndvi(geom, year)
    img = col.mean().rename("ndvi").addBands(col.count().rename("n"))
    kw = dict(geometry=geom, scale=30, maxPixels=1e10, tileScale=4)
    ndvi = img.select("ndvi").reduceRegion(ee.Reducer.mean(), **kw)
    n = img.select("n").reduceRegion(ee.Reducer.median(), **kw)
    imp = (ee.ImageCollection(IMPERVIOUS).filter(ee.Filter.stringContains("system:index", f"_{year}_"))
           .first().reduceRegion(ee.Reducer.mean(), **kw))
    cy = min(year, 2023)
    can = (ee.ImageCollection(CANOPY).filter(ee.Filter.eq("year", cy))
           .filter(ee.Filter.stringContains("system:index", "CONUS")).first()
           .select("Science_Percent_Tree_Canopy_Cover").reduceRegion(ee.Reducer.mean(), **kw))
    out = ee.Dictionary({"ndvi": ndvi.get("ndvi"), "n": n.get("n"), "scenes": col.size(),
                         "imp": imp.get("b1"), "can": can.get("Science_Percent_Tree_Canopy_Cover")}).getInfo()
    return {"city": feature["properties"]["city"], "year": year, "ndvi": out["ndvi"],
            "clear_median": out["n"], "scenes": out["scenes"], "impervious": out["imp"],
            "canopy": out["can"]}


def pull(workers=6):
    init()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if CSV.exists():
        with CSV.open() as fh:
            done = {(r["city"], int(r["year"])) for r in csv.DictReader(fh)}
    else:
        with CSV.open("w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()
    feats = urban_areas.load()["features"]
    jobs = [(f, y) for f in feats for y in YEARS if (f["properties"]["city"], y) not in done]

    def run(job):
        for attempt in range(3):
            try:
                return city_year(*job)
            except Exception as e:  # Earth Engine timeouts: retry, then report
                err = e
        print("FAILED", job[0]["properties"]["city"], job[1], err, flush=True)
        return None

    with ThreadPoolExecutor(workers) as ex, CSV.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        for row in ex.map(run, jobs):
            if row:
                w.writerow(row)
                fh.flush()
                print(row, flush=True)


if __name__ == "__main__":
    pull()
