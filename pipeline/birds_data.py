"""Bird model inputs (ticket 17, methodology "Birds, fixed before fitting").

- ``checklists()``: eBird checklists that pass the rule (complete, stationary or
  traveling, 5 to 300 minutes, at most 5 km, starting 5 to 12 in the morning,
  April 15 to July 15, inside the city's 2020 urban area or within 2 km of it).
- ``taxonomy()``: eBird taxonomy (family of each species), from the eBird API.
- ``water()``: NHD perennial streams (Flowline FCode 46006), double line rivers
  (Area FType 460, perennial) and perennial lakes, ponds and reservoirs
  (Waterbody FCode 39004 and 39009 to 39012, and 43600, a reservoir with no
  further type) around each city, from The National Map. Artificial paths
  (FCode 55800) are left out, since they also run through intermittent lakes.
  The Santa Cruz in Tucson is coded intermittent and comes from the river model.
- ``santa_cruz_miles()``: each location's distance to the Heritage and northwest
  reaches of the Santa Cruz and its river mile below the reach's outfall.
  Outfalls: Agua Nueva (OpenStreetMap, 32.2876 N 111.0272 W) and the Heritage
  outfall, 0.3 river miles above the Starr Pass Boulevard crossing, where the
  Living River (2024, p. 11) puts the end of a 240 gpm flow.
- ``ndvi()``: mean summer NDVI within 500 m of each location in each year, from
  the same Landsat scenes and masks as greenness (Earth Engine).

Raw and derived files stay in data/raw/v5/ebird and data/raw/v5/birds (git
ignored; eBird's terms of use).
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from shapely import contains_xy, distance, points
from shapely.geometry import LineString, Point, shape
from shapely.ops import linemerge, transform, unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import urban_areas  # noqa: E402

EBIRD = ROOT / "data" / "raw" / "v5" / "ebird"
OUT = ROOT / "data" / "raw" / "v5" / "birds"
NHD_URL = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/{layer}/query"
NHD_QUERIES = {"flowline": (6, "FCODE=46006"), "area": (9, "FTYPE=460 AND FCODE=46006"),
               "waterbody": (12, "FCODE IN (39004,39009,39010,39011,39012,43600)")}
TAXONOMY_URL = "https://api.ebird.org/v2/ref/taxonomy/ebird?fmt=json"
BUFFER_UA_M = 2000
NEAR_M = 500
SEASON = (415, 715)          # April 15 to July 15, as month*100+day
HOURS = (5, 11)              # start from 5:00 to 11:59
METERS_PER_MILE = 1609.344
AGUA_NUEVA = (-111.0272, 32.2876)
STARR_PASS = (-110.9855, 32.2085)
HERITAGE_ABOVE_STARR_PASS_MI = 0.3

TO_M = Transformer.from_crs(4326, 5070, always_xy=True)


def _proj(geom):
    return transform(TO_M.transform, geom)


def checklists() -> pd.DataFrame:
    """Checklists that pass the rule, one row each."""
    ck = pd.concat(pd.read_csv(f, parse_dates=["date"]) for f in sorted(glob.glob(str(EBIRD / "checklists_*.csv.gz"))))
    md = ck.date.dt.month * 100 + ck.date.dt.day
    hr = pd.to_numeric(ck.time.str[:2], errors="coerce")
    keep = (ck.complete & ck.protocol.isin(["P21", "P22"]) & ck.duration_min.between(5, 300)
            & (ck.distance_km.fillna(0) <= 5) & md.between(*SEASON) & hr.between(*HOURS))
    s = ck[keep].copy()
    x, y = TO_M.transform(s.lon.values, s.lat.values)
    inside = np.zeros(len(s), bool)
    for f in urban_areas.load()["features"]:
        city = f["properties"]["city"]
        g = _proj(shape(f["geometry"])).buffer(BUFFER_UA_M)
        i = (s.city == city).values
        inside[i] = contains_xy(g, x[i], y[i])
    s = s[inside].copy()
    s["year"] = s.date.dt.year
    s["doy"] = s.date.dt.dayofyear
    s["hour"] = hr[keep][inside].values + pd.to_numeric(s.time.str[3:5], errors="coerce").fillna(0).values / 60
    s["traveling"] = (s.protocol == "P22").astype(int)
    s["distance_km"] = s.distance_km.where(s.traveling == 1, 0.0).fillna(0.0)
    s["observers"] = s.observers.fillna(1).clip(lower=1)
    return s.reset_index(drop=True)


def counts(ids: set[str]) -> pd.DataFrame:
    """Species detected on the given checklists."""
    parts = []
    for f in sorted(glob.glob(str(EBIRD / "counts_*.csv.gz"))):
        c = pd.read_csv(f, usecols=["checklist", "species"])
        parts.append(c[c.checklist.isin(ids)])
    return pd.concat(parts, ignore_index=True)


def exotic() -> pd.DataFrame:
    """Share of each species' records flagged introduced (N, P or X) in each county."""
    rows = []
    for f in sorted(glob.glob(str(EBIRD / "exotic_*.csv"))):
        county = Path(f).stem.split("_", 1)[1]
        e = pd.read_csv(f).fillna(0)
        flagged = sum(e[c] for c in e.columns if c in ("n_N", "n_P", "n_X"))
        total = flagged + e.get("n_native", 0)
        rows.append(pd.DataFrame({"county": county, "species": e.species, "introduced_share": flagged / total}))
    return pd.concat(rows, ignore_index=True)


def taxonomy() -> pd.DataFrame:
    p = OUT / "ebird_taxonomy.json"
    if not p.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        key = (Path.home() / ".config" / "ebird" / "key").read_text().strip()
        r = requests.get(TAXONOMY_URL, headers={"X-eBirdApiToken": key}, timeout=300)
        r.raise_for_status()
        p.write_text(r.text)
    t = pd.DataFrame(json.loads(p.read_text()))
    return t[["sciName", "comName", "category", "familySciName", "familyComName"]]


def _nhd(layer: int, where: str, bbox: tuple) -> list:
    feats, offset = [], 0
    while True:
        params = {"where": where, "geometry": ",".join(map(str, bbox)), "geometryType": "esriGeometryEnvelope",
                  "inSR": 4326, "outSR": 4326, "spatialRel": "esriSpatialRelIntersects",
                  "outFields": "FCODE,GNIS_NAME", "returnGeometry": "true", "f": "geojson",
                  "resultOffset": offset, "resultRecordCount": 1000}
        for attempt in range(4):
            try:
                r = requests.get(NHD_URL.format(layer=layer), params=params, timeout=300)
                d = r.json()
                break
            except Exception:
                if attempt == 3:
                    raise
        got = d.get("features", [])
        feats += got
        if len(got) < 1000:
            return feats
        offset += 1000


def water() -> dict:
    """NHD water features per city (GeoJSON in EPSG:4326), cached in data/raw/v5/birds."""
    out = {}
    for f in urban_areas.load()["features"]:
        city = f["properties"]["city"]
        p = OUT / f"nhd_{city.replace(' ', '_').lower()}.geojson"
        if not p.exists():
            OUT.mkdir(parents=True, exist_ok=True)
            minx, miny, maxx, maxy = shape(f["geometry"]).bounds
            pad = 0.04
            bbox = (minx - pad, miny - pad, maxx + pad, maxy + pad)
            feats = []
            for kind, (layer, where) in NHD_QUERIES.items():
                for g in _nhd(layer, where, bbox):
                    g["properties"]["kind"] = kind
                    feats.append(g)
            p.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        out[city] = json.loads(p.read_text())
    return out


def water_distance(loc: pd.DataFrame) -> np.ndarray:
    """Distance (m) from each location to the nearest NHD water feature of its city."""
    w = water()
    dist = np.full(len(loc), np.inf)
    for city, fc in w.items():
        i = (loc.city == city).values
        if not i.any() or not fc["features"]:
            continue
        geom = unary_union([_proj(shape(g["geometry"])) for g in fc["features"] if g.get("geometry")])
        x, y = TO_M.transform(loc.lon.values[i], loc.lat.values[i])
        dist[i] = distance(points(x, y), geom)
    return dist


def _santa_cruz() -> LineString:
    d = json.loads((ROOT / "data" / "raw" / "v5" / "nhd_santacruz_rillito.geojson").read_text())
    lines = [_proj(shape(f["geometry"])) for f in d["features"] if f["properties"]["gnis_name"] == "Santa Cruz River"]
    m = linemerge(unary_union(lines))
    if m.geom_type == "MultiLineString":
        m = max(m.geoms, key=lambda g: g.length)
    return m


def santa_cruz_miles(loc: pd.DataFrame) -> pd.DataFrame:
    """For Tucson locations: distance (m) to each reach and river mile below its outfall."""
    line = _santa_cruz()
    # NHD lines run downstream; mile 0 of a reach is its outfall
    sp = line.project(_proj(Point(*STARR_PASS)))
    her0 = sp - HERITAGE_ABOVE_STARR_PASS_MI * METERS_PER_MILE
    nw0 = line.project(_proj(Point(*AGUA_NUEVA)))
    reaches = {"heritage": (her0, nw0), "northwest": (nw0, nw0 + 23 * METERS_PER_MILE)}
    x, y = TO_M.transform(loc.lon.values, loc.lat.values)
    out = pd.DataFrame(index=loc.index)
    for k, (a, b) in reaches.items():
        seg = _substring(line, a, b)
        pts = points(x, y)
        out[f"{k}_dist_m"] = np.where(loc.city.values == "Tucson", distance(pts, seg), np.inf)
        out[f"{k}_mile"] = [(line.project(Point(px, py)) - a) / METERS_PER_MILE for px, py in zip(x, y)]
    return out


def _substring(line: LineString, a: float, b: float) -> LineString:
    from shapely.ops import substring
    return substring(line, max(a, 0.0), min(b, line.length))


def ndvi(loc: pd.DataFrame, years=range(2002, 2025), workers=6) -> pd.DataFrame:
    """Mean summer NDVI within 500 m of each location and year (Earth Engine), cached."""
    import ee
    from pipeline import greenness_data as G
    p = OUT / "location_ndvi.csv"
    done = set()
    if p.exists():
        with p.open() as fh:
            done = {(r["city"], int(r["year"])) for r in csv.DictReader(fh)}
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="") as fh:
            csv.writer(fh).writerow(["city", "locality", "year", "ndvi500"])
    G.init()
    jobs = [(c, y) for c in sorted(loc.city.unique()) for y in years if (c, y) not in done]

    def one(job):
        city, year = job
        L = loc[loc.city == city]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(NEAR_M),
                                              {"locality": r.locality}) for r in L.itertuples()])
        img = G.summer_ndvi(fc.geometry().bounds(), year).mean().rename("ndvi")
        for attempt in range(3):
            try:
                res = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=30, tileScale=4).getInfo()
                return [(city, f["properties"]["locality"], year, f["properties"].get("mean")) for f in res["features"]]
            except Exception as e:
                err = e
        print("FAILED", city, year, err, flush=True)
        return []

    with ThreadPoolExecutor(workers) as ex, p.open("a", newline="") as fh:
        w = csv.writer(fh)
        for rows in ex.map(one, jobs):
            w.writerows(rows)
            fh.flush()
            if rows:
                print(rows[0][0], rows[0][2], len(rows), flush=True)
    return pd.read_csv(p)


TBC_URL = "http://db.tucsonbirds.org:82/Results/SpeciesNumber"


def _tbc_page(period: str, page: int) -> str:
    import time
    for attempt in range(5):
        try:
            r = requests.get(TBC_URL, params={"SelectedRoute": -1, "SelectedSurveyPeriod": period, "page": page},
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
            r.raise_for_status()
            return r.text
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"TBC portal did not answer for {period} page {page}")


def tbc(years=range(2002, 2025)) -> pd.DataFrame:
    """Tucson Bird Count: species recorded at each survey point in each spring period
    (April 15 to May 15), from the TBC data portal's species number table. Each year is
    cached as it is fetched, in data/raw/v5/birds/tbc/."""
    import html
    import re
    import time
    d = OUT / "tbc"
    d.mkdir(parents=True, exist_ok=True)
    for y in years:
        p = d / f"spring_{y}.csv"
        if p.exists():
            continue
        period = f"{y % 100:02d}02"
        rows, page, last = [], 1, 1
        while page <= last:
            text = _tbc_page(period, page)
            pages = [int(x) for x in re.findall(r"page=(\d+)", text)]
            last = max([last, page] + pages)
            body = text[text.find("<tbody>"):text.find("</tbody>")]
            got = [[html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
                   for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S)]
            rows += [{"year": y, "site": g[0], "species": int(g[1])} for g in got if len(g) == 2 and g[1].isdigit()]
            page += 1
            time.sleep(0.5)
        pd.DataFrame(rows, columns=["year", "site", "species"]).drop_duplicates(["year", "site"]).to_csv(p, index=False)
        print("TBC", y, len(rows), flush=True)
    return pd.concat([pd.read_csv(d / f"spring_{y}.csv", dtype={"site": str}) for y in years], ignore_index=True)


def locations(ck: pd.DataFrame) -> pd.DataFrame:
    """One row per city and eBird locality, at the locality's mean position."""
    return ck.groupby(["city", "locality"], as_index=False)[["lat", "lon"]].mean()


if __name__ == "__main__":
    ck = checklists()
    loc = locations(ck)
    print(len(ck), "checklists", len(loc), "locations")
    taxonomy()
    water()
    ndvi(loc)
