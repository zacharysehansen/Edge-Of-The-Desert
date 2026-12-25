"""Paving on newly built land in Tucson, by use. It also reproduces the acres per 1,000 people used in the design.

Compact: 2020 Census blocks in the Tucson urban area with 20 or more homes, at least half built from 2001 to 2020
(Annual NLCD), 6 to 10 homes an acre. Spread out: all land in the urban area built from 2001 to 2020, shops and roads
included, as in the 141 acres per 1,000 people. Business: the part of that land in the commercial class (NLCD 24).
Earth Engine does not return its census counts, so people and homes come from the Census Bureau's block file.
Run from the repo root: python -m rule_tests.new_land_paving
"""
import json
from concurrent.futures import ThreadPoolExecutor

import ee
import pandas as pd

ACRE = 4046.8564
TUCSON = "88732"
LAND = "data/raw/v5/greenness/tucson_blocks_2020.csv"
PEOPLE = "data/raw/v5/census_ua/blocks/pima_blocks_2020.csv"
OUT = "data/raw/v5/greenness/new_blocks_paving.csv"


def nlcd(product: str, year: int) -> ee.Image:
    images = ee.ImageCollection(f"projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/{product}")
    return images.filter(ee.Filter.stringContains("system:index", f"_{year}_")).first().select("b1")


def new_blocks() -> pd.DataFrame:
    land, people = (pd.read_csv(f, dtype={"GEOID20": str, "UACE20": str}) for f in (LAND, PEOPLE))
    print("Pima people", people.POP20.sum(), "blank counts", people[["POP20", "HOUSING20"]].isna().sum().sum(),
          "repeated blocks", people.GEOID20.duplicated().sum() + land.GEOID20.duplicated().sum())
    if people.POP20.sum() != 1_043_433 or people.GEOID20.duplicated().any() or land.isna().any().any():
        raise ValueError("the block files are blank, repeated or incomplete")
    pinal = ~land.GEOID20.str.startswith("04019")
    print("blocks left out, in Pinal County", pinal.sum())
    land = land[~pinal]
    d = land.merge(people, on="GEOID20", how="left", validate="one_to_one")
    if d.POP20.isna().any():
        raise ValueError(f"{d.POP20.isna().sum()} blocks have no census count")
    return d[(d.UACE20 == TUCSON) & (d.HOUSING20 >= 20) & (d.new / d.area >= 0.5)].copy()


def main() -> None:
    ee.Initialize(project="edge-of-the-dessert")
    d = new_blocks()
    paved = nlcd("FRACTIONAL_IMPERVIOUS_SURFACE", 2020).rename("paved")
    then, now = nlcd("LANDCOVER", 2001), nlcd("LANDCOVER", 2020)

    def built(i: ee.Image) -> ee.Image:
        return i.gte(21).And(i.lte(24))
    new = built(now).And(built(then).Not())
    tucson = next(f for f in json.load(open("data/raw/v5/census_ua/urban_areas.geojson"))["features"]
                  if f["properties"]["city"] == "Tucson")
    town = ee.Geometry(tucson["geometry"])

    def blocks(some: list[str]) -> list[dict]:
        f = ee.FeatureCollection("TIGER/2020/TABBLOCK20").filter(ee.Filter.inList("GEOID20", some))
        f = paved.reduceRegions(f, ee.Reducer.mean().setOutputs(["paved"]), 30)
        return [q["properties"] for q in f.select(["GEOID20", "paved"], None, False).getInfo()["features"]]

    def region(mask: ee.Image) -> dict:
        image = paved.addBands(ee.Image.pixelArea().divide(ACRE).rename("acres")).updateMask(mask)
        r = ee.Reducer.mean().combine(ee.Reducer.sum(), sharedInputs=True)
        q = image.reduceRegion(r, town, 30, "EPSG:32612", maxPixels=1e10, tileScale=4).getInfo()
        return {"acres": q["acres_sum"], "paved": q["paved_mean"]}

    ids = d.GEOID20.tolist()
    with ThreadPoolExecutor(6) as ex:
        parts = ex.map(blocks, [ids[i:i + 80] for i in range(0, len(ids), 80)])
        regions = ex.map(region, [new, new.And(now.eq(24)), ee.Image(1)])
        got = pd.DataFrame([r for p in parts for r in p])
        everything, business, urban = regions
    d = d.merge(got, on="GEOID20", how="left", validate="one_to_one")
    print("new blocks", len(d), "without a paving value", int(d.paved.isna().sum()))
    if d.paved.isna().any() or not d.paved.between(0, 100).all():
        raise ValueError("blank or impossible paving")
    d.to_csv(OUT, index=False)
    acres = d.area / ACRE
    density = d.HOUSING20 / acres
    groups = {"all new home blocks": density > 0,
              "compact, 6 to 10 homes an acre": density.between(6, 10, "left")}
    for name, i in groups.items():
        print(f"{name}: {i.sum()} blocks, {d.POP20[i].sum():,.0f} people, "
              f"{acres[i].sum() / d.POP20[i].sum() * 1000:.0f} acres per 1,000 people, "
              f"paved {(d.paved * acres)[i].sum() / acres[i].sum():.1f}%")
    print(f"all land built 2001 to 2020: {everything['acres']:,.0f} acres, paved {everything['paved']:.1f}%")
    print(f"commercial part: {business['acres']:,.0f} acres, paved {business['paved']:.1f}%")
    print(f"urban area: {urban['acres']:,.0f} acres")


if __name__ == "__main__":
    main()
