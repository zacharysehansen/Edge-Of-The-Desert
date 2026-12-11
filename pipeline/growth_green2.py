"""Greenness of new development, second version (the first, growth_green.py, failed its sealed test).

RULE, fixed 2026-12-11 before any of the cities below was read.

Developed on the 6 design cities and the first 12 sealed cities, now spent.
Seven forms were compared there; kept is effect = a_class + b x (desert NDVI -
mean), fitted by least absolute deviations (so Palm Springs and Las Vegas do
not set the answer), cities equal and km2 weighted within a city.

Sealed cities, second set: the 2020 Census urban areas of 10,000 to 49,999
people in the same three desert ecoregions. Same data and the same three pass
marks as growth_green.py. Read once.

    python -I pipeline/growth_green2.py sealed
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
from pipeline import growth_green as X  # noqa: E402

CSV = X.OUT / "growth_sealed2.csv"
UA = ROOT / "data/raw/v5/census_ua"


def fit(e):
    w = (e.km2 / e.groupby("city").km2.transform("sum")).values
    mid = e.desert.mean()
    A = np.column_stack([(e.cls == k).astype(float) for k in X.CLASSES] + [e.desert - mid])
    ww = w.copy()
    for _ in range(60):  # iteratively reweighted least squares toward least absolute deviations
        B = np.linalg.solve((A.T * ww) @ A + 1e-9 * np.eye(5), (A.T * ww) @ e.effect.values)
        ww = w / np.maximum(np.abs(e.effect.values - A @ B), 0.01)
    f = lambda q: q.cls.map(dict(zip(X.CLASSES, B[:4]))) + B[4] * (q.desert - mid)
    f.params = {"a": dict(zip(X.CLASSES, B[:4].tolist())), "b": float(B[4]), "mean_desert": float(mid)}
    return f


def development():
    return X.effects(pd.concat([X.pull("design"), X.pull("sealed")], ignore_index=True))


def cities():
    import ee
    from osgeo import ogr
    from shapely.geometry import mapping, shape
    ogr.UseExceptions()
    pop = pd.read_excel(UA / "2020_Census_ua_list_all.xlsx", dtype={"UACE": str}).set_index("UACE").POP
    ds = ogr.Open(str(UA / "tl_2023_us_uac20.shp"))
    c = {}
    for f in ds.GetLayer():
        k, lon, lat = f.GetField("UACE20"), float(f.GetField("INTPTLON20")), float(f.GetField("INTPTLAT20"))
        if 10000 <= pop.get(k, 0) < 50000 and -120 < lon < -98 and lat < 39:
            c[k] = (f.GetField("NAME20"), lon, lat, json.loads(f.GetGeometryRef().ExportToJson()))
    eco = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").filter(
        ee.Filter.inList("ECO_NAME", ["Sonoran desert", "Mojave desert", "Chihuahuan desert"]))
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([v[1], v[2]]), {"u": k}) for k, v in c.items()])
    got = fc.filterBounds(eco.geometry()).aggregate_array("u").getInfo()
    return [(c[k][0], mapping(shape(c[k][3]).simplify(0.0005))) for k in got]


def sealed():
    e = development()
    f = fit(e)
    print(f.params)
    if CSV.exists():
        d = pd.read_csv(CSV)
    else:
        from pipeline import greenness_data as G
        G.init()
        jobs = cities()
        print(len(jobs), "cities:", [j[0] for j in jobs])
        with ThreadPoolExecutor(8) as ex:
            d = pd.DataFrame([r for rs in ex.map(lambda j: X._city(*j), jobs) for r in rs])
        d.to_csv(CSV, index=False)
    s = X.effects(d)
    p, zero = f(s), pd.Series(0.0, s.index)
    low = s.cls.isin((21, 22))
    (a, ac), (z, zc) = X.rmse(s, p), X.rmse(s, zero)
    la, lz = X.rmse(s[low], p)[0], X.rmse(s[low], zero)[0]
    wins = sum(ac[c] < zc[c] for c in ac)
    print(s.assign(pred=p).round(3).to_string())
    ok = (a < z, wins >= len(ac) * 2 / 3, la < lz)
    print(f"1 pooled {a:.4f} vs {z:.4f} {ok[0]}\n2 cities {wins}/{len(ac)} {ok[1]}\n3 open+low {la:.4f} vs {lz:.4f} {ok[2]}\n{'PASS' if all(ok) else 'FAIL'}")


if __name__ == "__main__":
    sealed()
