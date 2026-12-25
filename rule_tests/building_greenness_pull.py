"""Greenness of newly built land and never built desert around Tucson, by 5 km square and land kind.

Writes data/raw/v5/greenness/building_squares.csv. Run from the repo root:
python -m rule_tests.building_greenness_pull [no_golf]
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np
import pandas as pd

OUT = "data/raw/v5/greenness/building_squares.csv"
OUT_NO_GOLF = "data/raw/v5/greenness/building_squares_no_golf.csv"
LAND = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/"
RED, NIR = (0.0061, 0.9047), (0.0412, 0.8462)  # Landsat 5 and 7 put on the Landsat 8 scale
SENSORS = {"LANDSAT/LT05/C02/T1_L2": ("SR_B3", "SR_B4", True), "LANDSAT/LE07/C02/T1_L2": ("SR_B3", "SR_B4", True),
           "LANDSAT/LC08/C02/T1_L2": ("SR_B4", "SR_B5", False), "LANDSAT/LC09/C02/T1_L2": ("SR_B4", "SR_B5", False)}


def nlcd(kind: str, year: int):
    return (ee.ImageCollection(LAND + kind).filter(ee.Filter.stringContains("system:index", f"_{year}_"))
            .first().select([0], ["b1"]))


def greenness(area, years):
    def ndvi(red, nir, old):
        def f(i):
            ok = i.select("QA_PIXEL").bitwiseAnd(1 | 2 | 8 | 16 | 32 | 128).eq(0).And(i.select("QA_RADSAT").eq(0))
            r, n = (i.select(b).multiply(2.75e-5).add(-0.2) for b in (red, nir))
            if old:
                r, n = r.multiply(RED[1]).add(RED[0]), n.multiply(NIR[1]).add(NIR[0])
            good = ok.And(r.gt(0)).And(n.gt(0))
            return n.subtract(r).divide(n.add(r)).rename("n").updateMask(good).toFloat()
        return f
    out = []
    for y in years:
        c = ee.ImageCollection([])
        for name, bands in SENSORS.items():
            c = c.merge(ee.ImageCollection(name).filterBounds(area).filterDate(f"{y}-05-01", f"{y}-11-01").map(ndvi(*bands)))
        out.append(c)
    whole = out[0]
    for c in out[1:]:
        whole = whole.merge(c)
    return whole.mean(), whole.count()


def golf_or_farm():
    """1 on golf courses (OpenStreetMap, plus 30 m) and on land that was crops or pasture in any year, 1985 to 2019."""
    shapes = []
    for x in json.load(open("data/raw/v5/golf/osm_golf.json"))["elements"]:
        if x.get("tags", {}).get("leisure") != "golf_course":
            continue
        rings = [x["geometry"]] if x.get("geometry") else [
            m["geometry"] for m in x.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
        if not rings:
            raise ValueError(f"golf course with no outline: {x.get('id')}")
        lines = [[(p["lon"], p["lat"]) for p in r] for r in rings]
        shapes += [ee.Feature(ee.Geometry.Polygon(q).buffer(30)) for q in lines if q[0] == q[-1]]
        if any(q[0] != q[-1] for q in lines):
            from shapely.geometry import LineString, mapping
            from shapely.ops import polygonize, unary_union
            loops = list(polygonize(unary_union([LineString(q) for q in lines])))
            if not loops:
                raise ValueError(f"golf course outline does not close: {x.get('id')}")
            shapes += [ee.Feature(ee.Geometry(mapping(g)).buffer(30)) for g in loops]
    golf = ee.Image(0).byte().paint(ee.FeatureCollection(shapes), 1)
    crops = ee.ImageCollection([nlcd("LANDCOVER", y).eq(82).Or(nlcd("LANDCOVER", y).eq(81)).toByte()
                                for y in range(1985, 2020)]).max()
    return golf.Or(crops)


def squares() -> list[tuple[int, int]]:
    import shapely
    from pyproj import Transformer
    from shapely.geometry import box, shape
    ring = shape(next(f for f in json.load(open("data/areas/areas.geojson"))["features"]
                      if f["properties"]["name"] == "Desert within 20 km of town")["geometry"])
    town = shape(next(f for f in json.load(open("data/areas/areas.geojson"))["features"]
                      if f["properties"]["name"] == "Tucson town area")["geometry"])
    to_m = Transformer.from_crs(4326, 32612, always_xy=True).transform
    zone = shapely.transform(ring.union(town).buffer(0), lambda p: np.column_stack(to_m(p[:, 0], p[:, 1])))
    x0, y0, x1, y1 = (int(v // 5000) for v in zone.bounds)
    return [(i, j) for i in range(x0, x1 + 1) for j in range(y0, y1 + 1)
            if zone.intersects(box(i * 5000, j * 5000, i * 5000 + 5000, j * 5000 + 5000))]


def main(no_golf: bool = False) -> None:
    ee.Initialize(project="edge-of-the-dessert")

    def ask(what):
        for t in range(4):
            try:
                return what.getInfo()["groups"]
            except ee.EEException:
                if t == 3:
                    raise
                time.sleep(5 * (t + 1))

    a, b, now = nlcd("LANDCOVER", 1985), nlcd("LANDCOVER", 1990), nlcd("LANDCOVER", 2019)
    was = a.eq(52).And(b.eq(52))
    still = was.And(nlcd("LANDCOVER", 2005).eq(52)).And(now.eq(52)).And(nlcd("LANDCOVER", 2023).eq(52))
    kind = ee.Image(0).where(still, 52)
    for k in (21, 22, 23, 24):
        kind = kind.where(was.And(now.eq(k)), k)
    if no_golf:
        kind = kind.where(golf_or_farm(), 0)
    kind = kind.selfMask().rename("kind").toInt()
    box = lambda sq: ee.Geometry.Rectangle(  # noqa: E731
        [sq[0] * 5000, sq[1] * 5000, sq[0] * 5000 + 5000, sq[1] * 5000 + 5000], "EPSG:32612", False)

    def land(sq):
        area = ee.Image.pixelArea().divide(4046.8564).addBands(kind)
        q = ask(area.reduceRegion(ee.Reducer.sum().group(1, "kind"), box(sq), 30, "EPSG:32612", maxPixels=1e9))
        return sq, {g["kind"]: g["sum"] for g in q}

    def green(sq):
        g = box(sq)
        early, n0 = greenness(g, range(1986, 1991))
        late, n1 = greenness(g, range(2020, 2025))
        names = ["early", "late", "clear_early", "clear_late", "paved"]
        img = ee.Image.cat([early, late, n0, n1, nlcd("FRACTIONAL_IMPERVIOUS_SURFACE", 2019)]).rename(names)
        r = ee.Reducer.mean().repeat(5).group(5, "kind")
        q = ask(img.updateMask(kind).addBands(kind).reduceRegion(r, g, 30, "EPSG:32612", maxPixels=1e9, tileScale=4))
        return [dict(x=sq[0], y=sq[1], kind=k["kind"], acres=acres[sq][k["kind"]],
                     **dict(zip(names, k["mean"], strict=True))) for k in q]

    todo = squares()
    with ThreadPoolExecutor(20) as ex:
        acres = dict(ex.map(land, todo))
        use = [q for q, v in acres.items() if v.get(52, 0) >= 50 and sum(v.get(k, 0) for k in (21, 22, 23, 24)) >= 20]
        built = [q for q, v in acres.items() if any(v.get(k, 0) for k in (21, 22, 23, 24))]
        print("squares with any new building", len(built), "with enough new building and desert", len(use), flush=True)
        rows = [r for part in ex.map(green, use) for r in part]
    d = pd.DataFrame(rows)
    print("squares asked", len(todo), "measured", d.groupby(["x", "y"]).ngroups, "rows", len(d))
    print("blank values", d.isna().sum().to_dict(), "repeated", d.duplicated(["x", "y", "kind"]).sum())
    print("fewest clear images", d[["clear_early", "clear_late"]].min().round(1).to_dict(),
          "greenness range", d[["early", "late"]].min().round(3).tolist(), d[["early", "late"]].max().round(3).tolist())
    print(d.groupby("kind").agg(squares=("x", "size"), acres=("acres", "sum")).round())
    print("mean paving by kind",
          {k: round(float(np.average(v.paved, weights=v.acres)), 1) for k, v in d.dropna().groupby("kind")})
    if d.isna().any().any() or d.duplicated(["x", "y", "kind"]).any():
        raise ValueError("blank or repeated rows, nothing saved")
    d.to_csv(OUT_NO_GOLF if no_golf else OUT, index=False)


if __name__ == "__main__":
    main("no_golf" in sys.argv[1:])
