"""Desert cities for wildfire development and the sealed final check (results, sec:firecities).

Rule, fixed before any of these cities' fires were looked at:
- 2020 Census urban areas of at least 50,000 people (Census 2020 urban area
  list) whose internal point lies in the RESOLVE 2017 Sonoran, Mojave or
  Chihuahuan desert ecoregions, plus the six cities of the design.
- Fire area = urban area plus a 10 km band (as pipeline/fire_data.areas).
- Left out if more than 1 percent of the fire area lies outside the United
  States (outside the TIGER 2023 counties) or any of it lies in Texas, whose
  nonfederal records the fire database has for only some years.
- Where fire areas overlap, the urban area with more people is kept.
- The new cities are split by a fixed random draw (numpy seed 20261210), half
  (rounded down) for development and the rest sealed. Sealed cities' fires are
  read only by the final check.

Writes data/raw/v5/wildfire/fire_cities.json (name, uace, population, group,
geometry of the urban area in EPSG:4326) and prints the list.

Downloads: https://www2.census.gov/geo/docs/reference/ua/2020_Census_ua_list_all.xlsx
into data/raw/v5/census_ua/.

Run: python -I pipeline/fire_cities.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import fire_data as F  # noqa: E402
from pipeline import urban_areas  # noqa: E402

UA_DIR = ROOT / "data" / "raw" / "v5" / "census_ua"
COUNTIES = ROOT / "data" / "raw" / "tiger" / "tl_2023_us_county.shp"
OUT = F.RAW / "fire_cities.json"
MIN_POP = 50_000
DESERTS = ["Sonoran desert", "Mojave desert", "Chihuahuan desert"]
SEED = 20261210
STATES_NEAR = {"04", "06", "32", "35", "49", "48"}  # AZ, CA, NV, NM, UT, TX


def _candidates() -> dict:
    import ee
    from osgeo import ogr
    ogr.UseExceptions()
    ee.Initialize(project="edge-of-the-dessert")
    pop = pd.read_excel(UA_DIR / "2020_Census_ua_list_all.xlsx", dtype={"UACE": str})
    pop = pop.set_index("UACE").POP
    big = set(pop[pop >= MIN_POP].index)
    ds = ogr.Open(str(UA_DIR / "tl_2023_us_uac20.shp"))
    feats = {}
    for f in ds.GetLayer():
        k = f.GetField("UACE20")
        if k in big:
            feats[k] = {"name": f.GetField("NAME20"), "pop": int(pop[k]),
                        "pt": (float(f.GetField("INTPTLON20")), float(f.GetField("INTPTLAT20"))),
                        "geom": shape(json.loads(f.GetGeometryRef().ExportToJson()))}
    eco = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").filter(ee.Filter.inList("ECO_NAME", DESERTS))
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(list(v["pt"])), {"uace": k}) for k, v in feats.items()])
    desert = set(fc.filterBounds(eco.geometry()).aggregate_array("uace").getInfo())
    design = set(urban_areas.UACE.values())
    return {k: v for k, v in feats.items() if k in desert | design}


def select() -> list[dict]:
    from osgeo import ogr
    ogr.UseExceptions()
    cand = _candidates()
    design = {v: k for k, v in urban_areas.UACE.items()}
    us, texas = [], []
    cds = ogr.Open(str(COUNTIES))
    for f in cds.GetLayer():
        st = f.GetField("STATEFP")
        if st in STATES_NEAR:
            g = shape(json.loads(f.GetGeometryRef().ExportToJson()))
            us.append(g)
            if st == "48":
                texas.append(g)
    us = F._project(unary_union(us), F.TO_ALBERS)
    texas = F._project(unary_union(texas), F.TO_ALBERS)
    rows = []
    for k, v in cand.items():
        area = F._project(v["geom"], F.TO_ALBERS).buffer(F.BAND_M)
        outside = area.difference(us).area / area.area
        in_texas = area.intersects(texas)
        rows.append({"uace": k, "name": v["name"], "pop": v["pop"], "design": design.get(k),
                     "outside_us": outside, "texas": in_texas, "area": area, "geom": v["geom"]})
    rows.sort(key=lambda r: -r["pop"])
    kept = []
    for r in rows:
        r["excluded"] = ("outside the United States" if r["outside_us"] > 0.01 else
                         "Texas" if r["texas"] else
                         next((f"overlaps {q['name']}" for q in kept if q["area"].intersects(r["area"])), None))
        if r["excluded"] is None:
            kept.append(r)
    new = sorted([r for r in kept if r["design"] is None], key=lambda r: r["uace"])
    order = np.random.default_rng(SEED).permutation(len(new))
    dev = {new[i]["uace"] for i in order[: len(new) // 2]}
    for r in rows:
        r["group"] = ("excluded" if r["excluded"] else "design" if r["design"] else
                      "development" if r["uace"] in dev else "sealed")
    out = [{"uace": r["uace"], "name": r["design"] or r["name"], "census_name": r["name"], "pop": r["pop"],
            "group": r["group"], "excluded": r["excluded"], "outside_us": round(r["outside_us"], 4),
            "geometry": mapping(r["geom"].simplify(urban_areas.SIMPLIFY_DEG))} for r in rows]
    OUT.write_text(json.dumps(out))
    return out


def write_tables() -> None:
    """The city list (no fire data) for the publication."""
    from pipeline.paths import GENERATED
    d = pd.DataFrame(load()).drop(columns="geometry")
    d.to_csv(GENERATED / "fire_cities_list.csv", index=False)

    def short(name):
        return name.split(",")[0].split("--")[0]

    o = "% Written by pipeline/fire_cities.py. Do not edit.\n"
    for key, group in (("Dev", "development"), ("Sealed", "sealed")):
        names = [short(x) for x in d[d.group == group].name]
        o += f"\\newcommand{{\\FireCities{key}}}{{{', '.join(names[:-1])} and {names[-1]}}}\n"
        o += f"\\newcommand{{\\FireCitiesN{key}}}{{{len(names)}}}\n"
    (GENERATED / "fire_cities_numbers.tex").write_text(o)


def load() -> list[dict]:
    return json.loads(OUT.read_text())


if __name__ == "__main__":
    for r in select():
        print(f"{r['group']:12s} {r['name']:45s} {r['pop']:>9,d}  {r['excluded'] or ''}")
    write_tables()
