"""How much greener or browner desert gets when it is built on (greenness revision).

RULE, fixed 2026-12-11 before any of the 12 sealed cities' greenness was read.

Data. In each 2020 Census urban area, the 30 m pixels that Annual NLCD calls
shrub and scrub (52) in 1990. Those still 52 in 2021 are the desert comparison;
those that are 21, 22, 23 or 24 (open, low, medium, high intensity) in 2021
were built on. Greenness is summer NDVI as in pipeline/greenness_data, averaged
over 1988-1992 (early) and 2019-2023 (late). The effect of building is the
change on built pixels less the change on the desert comparison. A city counts
if it has 1 km2 of the comparison, and a class in it if it has 1 km2.

Models, chosen between on the six design cities only, by leaving one out:
  class_mean  effect = the class's mean effect
  level       effect = the class's mean greenness level - the city's desert NDVI
  slope       effect = a_class + b x desert NDVI, one b for all classes
desert NDVI is the late NDVI of the comparison pixels.

Pass, on the 12 sealed cities, read once, model fitted on the six:
  1. pooled error (root mean square over city and class, weighted by built km2
     within a city, cities equal) below that of "building changes nothing"
  2. the same in at least two thirds of the sealed cities that count
  3. criterion 1 again on open and low intensity land alone (21, 22), the land
     sprawl builds, because dense land is the easy part

    python -I pipeline/growth_green.py design    # the six
    python -I pipeline/growth_green.py develop   # choose the model
    python -I pipeline/growth_green.py sealed    # pull and score the 12, once
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "raw" / "v5" / "greenness"
CLASSES = (21, 22, 23, 24)
DESIGN = {"Tucson", "Phoenix", "Las Vegas", "Albuquerque", "El Paso", "Las Cruces"}


def _city(name, geometry):
    import ee
    from pipeline import greenness_data as G
    g = ee.Geometry(geometry)
    col = ee.ImageCollection("projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER")
    lc = lambda y: col.filter(ee.Filter.stringContains("system:index", f"_{y}_")).first().select("b1")
    mean = lambda ys: ee.ImageCollection([G.summer_ndvi(g, y).mean().rename("ndvi") for y in ys]).mean()
    a, b = lc(1990), lc(2021)
    img = mean(range(1988, 1993)).rename("early").addBands(mean(range(2019, 2024)).rename("late"))
    grp = b.where(b.gte(21).And(b.lte(24)).Not().And(b.neq(52)), 0).updateMask(a.eq(52)).rename("grp").toInt()
    kw = dict(geometry=g, scale=30, maxPixels=1e10, tileScale=8)
    m = img.addBands(grp).reduceRegion(ee.Reducer.mean().repeat(2).group(2, "grp"), **kw).getInfo()["groups"]
    n = grp.reduceRegion(ee.Reducer.frequencyHistogram(), **kw).getInfo()["grp"]
    return [{"city": name, "cls": x["grp"], "early": x["mean"][0], "late": x["mean"][1],
             "km2": n.get(str(x["grp"]), 0) * 9e-4} for x in m]


def pull(group: str) -> pd.DataFrame:
    path = OUT / f"growth_{group}.csv"
    if path.exists():
        return pd.read_csv(path)
    from pipeline import greenness_data as G, urban_areas
    G.init()
    if group == "design":
        jobs = [(f["properties"]["city"], f["geometry"]) for f in urban_areas.load()["features"]]
    else:
        cities = json.loads((ROOT / "data/raw/v5/wildfire/fire_cities.json").read_text())
        jobs = [(c["name"], c["geometry"]) for c in cities if c["name"] not in DESIGN]
    with ThreadPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(lambda j: _city(*j), jobs) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv(path, index=False)
    return d


def effects(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c, x in d.groupby("city"):
        x = x.set_index("cls")
        if 52 not in x.index or x.km2[52] < 1:
            print(f"  {c}: under 1 km2 of desert comparison, left out")
            continue
        base = x.late[52] - x.early[52]
        out += [{"city": c, "cls": k, "desert": x.late[52], "effect": x.late[k] - x.early[k] - base, "km2": x.km2[k]}
                for k in CLASSES if k in x.index and x.km2[k] >= 1]
    return pd.DataFrame(out)


def fit(e: pd.DataFrame, kind: str):
    if kind == "class_mean":
        m = e.groupby("cls").effect.mean()
        return lambda q: q.cls.map(m)
    b = -1.0
    if kind == "slope":
        g = e.groupby("cls")
        x, y = e.desert - g.desert.transform("mean"), e.effect - g.effect.transform("mean")
        b = float((x * y).sum() / (x * x).sum())
    a = (e.effect - b * e.desert).groupby(e.cls).mean()
    f = lambda q: q.cls.map(a) + b * q.desert
    f.params = {"a": a.to_dict(), "b": b}
    return f


def rmse(e, pred):
    """Weighted by built km2 within a city, cities equal. Returns pooled and per city."""
    s = {c: np.average((x.effect - pred[x.index]) ** 2, weights=x.km2) for c, x in e.groupby("city")}
    return np.sqrt(np.mean(list(s.values()))), {c: np.sqrt(v) for c, v in s.items()}


def develop():
    e = effects(pull("design"))
    print(e.pivot(index="city", columns="cls", values="effect").round(3).to_string())
    zero = pd.Series(0.0, e.index)
    scores = {}
    for kind in ("class_mean", "level", "slope"):
        p = pd.Series(0.0, e.index)
        for c in e.city.unique():
            t = e[e.city == c]
            p[t.index] = fit(e[e.city != c], kind)(t)
        low = e.cls.isin((21, 22))
        scores[kind] = rmse(e, p)[0]
        n = sum(rmse(e, p)[1][c] < rmse(e, zero)[1][c] for c in e.city.unique())
        print(f"{kind:11} all {rmse(e,p)[0]:.4f} vs {rmse(e,zero)[0]:.4f}; 21+22 {rmse(e[low],p)[0]:.4f} vs {rmse(e[low],zero)[0]:.4f}; cities {n}/6")
    best = min(scores, key=scores.get)
    print("chosen:", best)
    return best, e


def sealed():
    best, e = develop()
    f = fit(e, best)
    print(getattr(f, "params", ""))
    s = effects(pull("sealed"))
    p, zero = f(s), pd.Series(0.0, s.index)
    low = s.cls.isin((21, 22))
    (a, ac), (z, zc) = rmse(s, p), rmse(s, zero)
    la, lz = rmse(s[low], p)[0], rmse(s[low], zero)[0]
    wins = sum(ac[c] < zc[c] for c in ac)
    print(s.assign(pred=p).round(3).to_string())
    for c in ac:
        print(f"  {c:42} model {ac[c]:.4f}  no change {zc[c]:.4f}  {'beats' if ac[c] < zc[c] else 'LOSES'}")
    print(f"1 pooled {a:.4f} vs {z:.4f}: {a < z}\n2 cities {wins}/{len(ac)} (need {int(np.ceil(len(ac)*2/3))}): {wins >= len(ac)*2/3}")
    print(f"3 open+low land {la:.4f} vs {lz:.4f}: {la < lz}\nPASS" if a < z and wins >= len(ac)*2/3 and la < lz else f"3 open+low land {la:.4f} vs {lz:.4f}: {la < lz}\nFAIL")


if __name__ == "__main__":
    {"design": lambda: print(pull("design")), "develop": develop, "sealed": sealed}[sys.argv[1]]()
