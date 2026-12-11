"""Plant cover of land built on, against the desert it replaced (greenness as people see it).

RULE, fixed 2026-12-11. By then class totals of NAIP greenness had been seen
for Tucson, Phoenix and Las Vegas, in favor of the team's expectation, and
none for any other city. That is why the marks below are harder than before.

Measure. Among 30 m pixels that were shrub and scrub in 1990 (Annual NLCD), up
to 300 of each kind in 2021: still scrub, or built on at class 21 (open), 22
(low), 23 (medium) or 24 (high). Around each, 15 m of NAIP aerial photograph
(2019 to 2023). Plant cover is the share of photo pixels whose NDVI is above a
cutoff. NAIP is not calibrated, so each city's photo NDVI is put on Sentinel 2's
scale first (least squares over its sample, May to October 2019 to 2023). The
cutoff is 0.30 on that scale; 0.25 and 0.40 are reported beside it.
Effect = plant cover of the built kind less that of the scrub, in points.

Models, chosen on the six design cities by leaving one out:
  class   the class's median effect
  slope   class effect + b x the city's desert plant cover, least absolute deviations

Pass, on the other cities with a scrub sample and at least one built kind (30
points each), read once, all four:
  1. pooled error below "building changes nothing"
  2. the same in two thirds of the cities
  3. fewer than 5 percent of models fitted to shuffled effects meet 1 and 2
     with an error as low as the model's
  4. resampling cities, better than "changes nothing" at least 95 percent of the time

    python -I pipeline/plant_cover.py develop | sealed
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/raw/v5/greenness"
KINDS = [21, 22, 23, 24, 52]
CUTS = [round(x, 2) for x in np.arange(-0.2, 0.61, 0.05)]
LIMITS = (0.30, 0.25, 0.40)


def sample(name, geometry):
    import ee
    g = ee.Geometry(geometry)
    col = ee.ImageCollection("projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER")
    lc = lambda y: col.filter(ee.Filter.stringContains("system:index", f"_{y}_")).first().select("b1")
    k = lc(2021).updateMask(lc(1990).eq(52))
    k = k.updateMask(k.remap(KINDS, [1] * 5, 0)).rename("k")
    pts = k.stratifiedSample(numPoints=300, classBand="k", region=g, scale=30, seed=7, geometries=True, tileScale=8)
    nd = (ee.ImageCollection("USDA/NAIP/DOQQ").filterBounds(g).filterDate("2019-01-01", "2023-12-31")
          .filter(ee.Filter.listContains("system:band_names", "N")).select(["R", "N"]).mosaic()
          .normalizedDifference(["N", "R"]))
    photo = ee.Image.cat([nd.rename("naip")] + [nd.gt(c).rename(f"c{i}") for i, c in enumerate(CUTS)])

    def s2ndvi(i):
        i = i.updateMask(i.select("SCL").remap([4, 5, 6, 7, 11], [1] * 5, 0))
        return i.normalizedDifference(["B8", "B4"])
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(g).filterDate("2019-01-01", "2023-12-31")
          .filter(ee.Filter.calendarRange(5, 10, "month")).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10))
          .map(s2ndvi).mean().rename("s2"))
    pts = pts.map(lambda f: f.buffer(15))
    d = photo.reduceRegions(pts, ee.Reducer.mean(), 2, tileScale=8)
    d = s2.reduceRegions(d, ee.Reducer.mean().setOutputs(["s2"]), 10, tileScale=8)
    cols = ["k", "s2", "naip"] + [f"c{i}" for i in range(len(CUTS))]
    d = d.filter(ee.Filter.notNull(cols))
    v = d.reduceColumns(ee.Reducer.toList(len(cols)), cols).get("list").getInfo()
    return pd.DataFrame(v, columns=cols).assign(city=name)


def pull(group):
    path = OUT / f"plant_{group}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["city"])
    from pipeline import greenness_data as G, growth_green as X, growth_green2 as X2, urban_areas
    import json
    G.init()
    if group == "design":
        jobs = [(f["properties"]["city"], f["geometry"]) for f in urban_areas.load()["features"]]
    else:
        ok = set(X.effects(pd.concat([X.pull("sealed"), pd.read_csv(X2.CSV)])).city)
        c = json.loads((ROOT / "data/raw/v5/wildfire/fire_cities.json").read_text())
        jobs = [(x["name"], x["geometry"]) for x in c] + X2.cities()
        jobs = [j for j in jobs if j[0] in ok]
    jobs = [j for j in jobs if j[0] not in set(done.city)]

    def run(j):
        for _ in range(2):
            try:
                return sample(*j)
            except Exception as exc:  # Earth Engine limits; a city still missing stops the test below
                err = exc
        print("FAILED", j[0], str(err)[:150], flush=True)
        return None
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(run, jobs):
            if r is not None:
                done = pd.concat([done, r], ignore_index=True) if len(done) else r
                done.to_csv(path, index=False)
    missing = {j[0] for j in jobs} - set(done.city)
    if missing:
        raise SystemExit(f"not pulled, run again: {sorted(missing)}")
    return done


def effects(d, limit=0.30):
    rows = []
    for city, x in d.groupby("city"):
        b, a = np.polyfit(x.naip, x.s2, 1)
        if b <= 0:
            print(f"  {city}: photo and satellite disagree (slope {b:.2f}), left out")
            continue
        cut = (limit - a) / b
        cover = pd.Series([np.interp(cut, CUTS, r) for r in x[[f"c{i}" for i in range(len(CUTS))]].values], x.index) * 100
        g = cover.groupby(x.k.astype(int)).agg(["mean", "size"])
        if 52 not in g.index or g["size"][52] < 30:
            continue
        rows += [{"city": city, "cls": k, "desert": g["mean"][52], "effect": g["mean"][k] - g["mean"][52],
                  "r": np.corrcoef(x.naip, x.s2)[0, 1], "cut": cut}
                 for k in KINDS[:4] if k in g.index and g["size"][k] >= 30]
    return pd.DataFrame(rows)


def fit(e, kind):
    med = e.groupby("cls").effect.median()
    if kind == "class":
        return lambda q: q.cls.map(med).fillna(0.0)
    ks = sorted(e.cls.unique())
    mid = e.desert.mean()
    A = np.column_stack([(e.cls == k).astype(float) for k in ks] + [e.desert - mid])
    w = np.ones(len(e))
    for _ in range(60):
        B = np.linalg.solve((A.T * w) @ A + 1e-6 * np.eye(len(ks) + 1), (A.T * w) @ e.effect.values)
        w = 1 / np.maximum(np.abs(e.effect.values - A @ B), 0.5)
    return lambda q: q.cls.map(dict(zip(ks, B))).fillna(0.0) + B[-1] * (q.desert - mid)


def errors(e, p):
    s = ((e.effect - p) ** 2).groupby(e.city).mean()
    return float(np.sqrt(s.mean())), s


def develop(d=None):
    d = pull("design") if d is None else d
    for lim in LIMITS:
        e = effects(d, lim)
        print(f"cutoff {lim}\n" + e.pivot(index="city", columns="cls", values="effect").round(1)
              .join(e.groupby("city")[["desert", "r", "cut"]].first().round(2)).to_string())
    e = effects(d)
    score = {}
    for kind in ("class", "slope"):
        p = pd.Series(0.0, e.index)
        for c in e.city.unique():
            p[e.city == c] = fit(e[e.city != c], kind)(e[e.city == c])
        score[kind] = errors(e, p)[0]
        print(kind, round(score[kind], 2), "vs nothing", round(errors(e, 0 * p)[0], 2), "cities",
              int((errors(e, p)[1] < errors(e, 0 * p)[1]).sum()))
    best = min(score, key=score.get)
    print("chosen", best)
    return best, e


def sealed():
    best, e = develop()
    s = effects(pull("sealed"))
    p = fit(e, best)(s)
    (a, ac), (z, zc) = errors(s, p), errors(s, 0 * p)
    n, wins = len(ac), int((ac < zc).sum())
    rng = np.random.default_rng(20261211)
    fake = []
    for _ in range(2000):
        q = e.copy()
        q["effect"] = rng.permutation(q.effect.values)
        fa, fc = errors(s, fit(q, best)(s))
        fake.append(fa <= a and fa < z and (fc < zc).sum() >= 2 * n / 3)
    diff = (ac - zc).values
    boot = np.mean([rng.choice(diff, n).mean() < 0 for _ in range(5000)])
    print(s.assign(pred=p).round(1).to_string())
    med = {}
    for k in KINDS[:4]:
        v = s[s.cls == k].effect
        b = np.percentile([np.median(rng.choice(v, len(v))) for _ in range(4000)], [2.5, 97.5])
        med[k] = {"median": float(v.median()), "cities": int(len(v)), "greener": int((v > 0).sum())}
        print(f"class {k}: {len(v)} cities, median {v.median():+.1f} points, 95% {b[0]:+.1f} to {b[1]:+.1f}, greener in {(v > 0).sum()}")
    for lim in LIMITS:
        x = effects(pull("sealed"), lim)
        print("cutoff", lim, x.groupby("cls").effect.agg(["median", lambda v: f"{(v > 0).sum()}/{len(v)}"]).round(1).to_dict())
    ok = (a < z, wins >= 2 * n / 3, np.mean(fake) < 0.05, boot >= 0.95)
    print(f"1 error {a:.2f} vs {z:.2f} {ok[0]}\n2 cities {wins}/{n} {ok[1]}\n3 shuffled passing {np.mean(fake):.3f} {ok[2]}\n4 resampled better {boot:.3f} {ok[3]}\n{'PASS' if all(ok) else 'FAIL'}")
    return {"error": a, "error_none": z, "cities": n, "wins": wins, "shuffled": float(np.mean(fake)), "boot": float(boot),
            "passes": all(ok), "classes": med, "tucson": e[e.city == "Tucson"].set_index("cls").effect.to_dict(),
            "tucson_desert": float(e[e.city == "Tucson"].desert.iloc[0]),
            "desert_median_other": float(pd.concat([e[e.city != "Tucson"], s]).groupby("city").desert.first().median()),
            "r_high": float(np.corrcoef(*pd.concat([e, s]).query("cls == 24")[["desert", "effect"]].values.T)[0, 1])}


if __name__ == "__main__":
    {"develop": develop, "sealed": sealed}[sys.argv[1]]()
