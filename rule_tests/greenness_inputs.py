"""Amounts the greenness result needs, measured near Tucson.

1. Desert that could be built on: scrub (Annual NLCD 52, 2024) within 20 km of town, slope under 15 percent, outside
   parks, preserves and federal land (PAD-US 2.0) and outside reservations (Census Bureau). State trust land counts,
   because the state sells it for building. New land goes on the nearest of it, as far out as the largest choice needs.
2. Greenness (Landsat, May to October, 2020 to 2024) of that desert and of the town.
3. Greenness gained for each point of plant cover: NAIP plant cover (cutoff 0.099, as in the basin test) against Landsat
   in 60 m circles at random spots in town, both 2023.
Run from the repo root: python -m rule_tests.greenness_inputs desert|cover
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np

from rule_tests.new_land_paving import ACRE, nlcd

NEED = 500 * 141 + 2780  # acres, the most desert any combination builds on
STEPS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]  # km from town
NAIP_CUT = 0.099
RESERVATIONS = "data/raw/v5/census_ua/reservations_near_tucson.geojson"  # Census Bureau, TIGERweb


def landsat(first: int, last: int, region: ee.Geometry) -> ee.Image:
    def score(i):
        clear = i.select("QA_PIXEL").bitwiseAnd(1 | 2 | 8 | 16 | 32 | 128).eq(0)
        red, near = (i.select(b).multiply(2.75e-5).add(-0.2) for b in ("SR_B4", "SR_B5"))
        return near.subtract(red).divide(near.add(red)).rename("ndvi").updateMask(clear.And(red.gt(0)).And(near.gt(0)))
    both = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
    return ee.ImageCollection([both.filterBounds(region).filterDate(f"{y}-05-01", f"{y}-11-01").map(score).mean()
                               for y in range(first, last + 1)]).mean()


def main(part: str) -> None:
    ee.Initialize(project="edge-of-the-dessert")
    areas = {f["properties"]["name"]: ee.Geometry(f["geometry"])
             for f in json.load(open("data/areas/areas.geojson"))["features"]}
    town, ring = areas["Tucson town area"], areas["Desert within 20 km of town"]
    fee = ee.FeatureCollection("USGS/GAP/PAD-US/v20/fee").filterBounds(ring).filter(ee.Filter.neq("Mang_Name", "SDOL"))
    outlines = json.load(open(RESERVATIONS))["features"]
    if len(outlines) != 2:
        raise ValueError("expected the Tohono O'odham and Pascua Yaqui reservations")
    tribal = ee.FeatureCollection([ee.Feature(ee.Geometry(f["geometry"])) for f in outlines])
    kept = ee.Image(0).byte().paint(fee, 1).paint(tribal, 1)
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003")).lt(8.5)  # 15 percent
    could = nlcd("LANDCOVER", 2024).eq(52).And(slope).And(kept.eq(0))
    in_town = ee.Image(0).byte().paint(ee.FeatureCollection([ee.Feature(town)]), 1)
    away = ee.FeatureCollection([ee.Feature(town)]).distance(25000).divide(1000).unmask(99).where(in_town, 0)
    ring_number = ee.Image(0).rename("step").toInt()
    for k, km in enumerate(STEPS[:-1], 1):
        ring_number = ring_number.where(away.gt(km), k)
    green = landsat(2020, 2024, ring)
    acres = ee.Image.pixelArea().divide(ACRE)

    def desert() -> None:
        q = acres.rename("a").addBands(green.multiply(acres).rename("g")).addBands(ring_number).updateMask(
            could.And(away.lte(STEPS[-1]))).reduceRegion(ee.Reducer.sum().repeat(2).group(2, "step"), ring, 90, "EPSG:32612",
                                                       maxPixels=1e10, tileScale=4).getInfo()["groups"]
        bands = {g["step"]: g["sum"] for g in q}
        if sorted(bands) != list(range(len(STEPS))):
            raise ValueError(f"some distances have no desert: {sorted(bands)}")
        total = green_sum = 0.0
        for k, km in enumerate(STEPS):
            total, green_sum = total + bands[k][0], green_sum + bands[k][1]
            enough = " <- enough" if total >= NEED else ""
            print(f"desert to {km} km: {total:,.0f} acres, greenness {green_sum / total:.3f}{enough}")

    def cover(seed: int) -> list[list[float]]:
        spots = ee.FeatureCollection.randomPoints(town, 40, seed)
        naip = ee.ImageCollection("USDA/NAIP/DOQQ").filterBounds(spots).filterDate("2023-01-01", "2023-12-31").mosaic()
        plants = naip.normalizedDifference(["N", "R"]).gt(NAIP_CUT).rename("cover")
        spots = spots.map(lambda f: f.buffer(60))
        pair = plants.reduceRegions(spots, ee.Reducer.mean().setOutputs(["cover"]), 2, "EPSG:32612")
        pair = landsat(2023, 2023, town).reduceRegions(pair, ee.Reducer.mean().setOutputs(["ndvi"]), 30, "EPSG:32612")
        return [[f["properties"].get("cover"), f["properties"].get("ndvi")]
                for f in pair.select(["cover", "ndvi"], None, False).getInfo()["features"]]

    if part == "desert":
        desert()
        return
    with ThreadPoolExecutor(12) as ex:
        got = [p for some in ex.map(cover, range(10)) for p in some]
    good = np.array([p for p in got if None not in p], float)
    print("cover points", len(got), "blank", len(got) - len(good), "impossible", int(((good < -0.2) | (good > 1)).sum()))
    if len(good) < len(got) or ((good < -0.2) | (good > 1)).any():
        raise ValueError("blank or impossible cover points")
    rng = np.random.default_rng(0)
    slopes = [np.polyfit(*good[i].T, 1)[0] for i in rng.integers(0, len(good), (1000, len(good)))]
    print("greenness for full plant cover", np.polyfit(*good.T, 1).round(3), np.percentile(slopes, [2.5, 97.5]).round(3),
          "correlation", round(float(np.corrcoef(good.T)[0, 1]), 2))


if __name__ == "__main__":
    main(sys.argv[1])
