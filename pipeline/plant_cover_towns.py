"""Tucson's plant cover effects on towns never used (greenness revision).

The engine changes greenness by Tucson's own measured effects of building on
scrub (open +6.0, low +5.5, medium -4.8, high -13.3 points of plant cover),
chosen after the plant cover test because the effect follows how green the
desert was. This checks that choice on towns never sampled.

RULE, fixed 2026-12-11 before any of these towns was sampled.

Towns. 2020 Census urban areas of 5,000 to 9,999 people whose center lies in
the Sonoran, Mojave or Chihuahuan desert (RESOLVE 2017), west of 98 W and south
of 39 N. Every desert urban area of 10,000 to 49,999 people was used before.

Measure. As pipeline/plant_cover.py (sample, effects at the 0.30 cutoff, at
least 30 scrub points and 30 points of a built kind, photo and satellite
agreeing). Green desert towns are those whose scrub plant cover is at least 8
percent, as in the seven places like Tucson seen before (Tucson 16.7).

Predictions for each green town and built kind:
  Tucson   Tucson's effects (the engine)
  median   the other cities' median effects (the engine before, growth_median_other_cities)
  nothing  zero

Pass, read once, all three, with at least 5 green towns (else inconclusive):
  1. pooled error (rms over town and kind) of Tucson below both median and nothing
  2. Tucson better than median in two thirds of the green towns
  3. resampling green towns, Tucson better than median at least 95 percent of the time
All towns, green or not, are reported beside it.

RESULT (2026-12-11): INCONCLUSIVE, 3 green towns of 17 measured.

    python -I pipeline/plant_cover_towns.py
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
from pipeline import plant_cover as P  # noqa: E402

UA = ROOT / "data/raw/v5/census_ua"
PATH = P.OUT / "plant_towns.csv"
GREEN = 8.0
KIND = {21: "open", 22: "low", 23: "medium", 24: "high"}


def towns():
    import ee
    from osgeo import ogr
    from shapely.geometry import mapping, shape
    ogr.UseExceptions()
    pop = pd.read_excel(UA / "2020_Census_ua_list_all.xlsx", dtype={"UACE": str}).set_index("UACE").POP
    ds = ogr.Open(str(UA / "tl_2023_us_uac20.shp"))
    c = {}
    for f in ds.GetLayer():
        k, lon, lat = f.GetField("UACE20"), float(f.GetField("INTPTLON20")), float(f.GetField("INTPTLAT20"))
        if 5000 <= pop.get(k, 0) < 10000 and -120 < lon < -98 and lat < 39:
            c[k] = (f.GetField("NAME20"), lon, lat, json.loads(f.GetGeometryRef().ExportToJson()))
    eco = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").filter(
        ee.Filter.inList("ECO_NAME", ["Sonoran desert", "Mojave desert", "Chihuahuan desert"]))
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([v[1], v[2]]), {"u": k}) for k, v in c.items()])
    got = fc.filterBounds(eco.geometry()).aggregate_array("u").getInfo()
    return [(c[k][0], mapping(shape(c[k][3]).simplify(0.0005))) for k in got]


def pull() -> pd.DataFrame:
    from pipeline import greenness_data as G
    G.init()
    done = pd.read_csv(PATH) if PATH.exists() else pd.DataFrame(columns=["city"])
    jobs = [j for j in towns() if j[0] not in set(done.city)]
    print(len(jobs), "towns to sample")

    def run(j):
        for _ in range(2):
            try:
                return P.sample(*j)
            except Exception as exc:
                err = exc
        print("FAILED", j[0], str(err)[:150], flush=True)
        return None
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(run, jobs):
            if r is not None and len(r):
                done = pd.concat([done, r], ignore_index=True) if len(done) else r
                done.to_csv(PATH, index=False)
    return done


def check() -> dict:
    g = json.loads((ROOT / "engine/growth_data.json").read_text())
    tuc = {k: g["growth"][v] for k, v in KIND.items()}
    med = {k: g["growth_median_other_cities"][v] for k, v in KIND.items()}
    e = P.effects(pull())
    e = e[e.cls.isin(KIND)].copy()
    e["tucson"], e["median"] = e.cls.map(tuc), e.cls.map(med)
    desert = e.groupby("city").desert.first()
    print(f"{desert.size} towns measured, scrub plant cover median {desert.median():.1f}")
    print(e.round(1).to_string())
    green = e[e.city.isin(desert[desert >= GREEN].index)]
    n = green.city.nunique()

    def err(d, col):
        return float(np.sqrt(np.mean((d.effect - d[col]) ** 2)))
    sq = green.assign(tucson=(green.effect - green.tucson) ** 2, median=(green.effect - green["median"]) ** 2)
    by = sq.groupby("city")[["tucson", "median"]].mean()
    out = {"towns": int(desert.size), "green": n, "desert_median": float(desert.median()),
           "all_tucson": err(e, "tucson") if len(e) else None, "all_median": err(e, "median") if len(e) else None,
           "all_nothing": float(np.sqrt(np.mean(e.effect ** 2))) if len(e) else None}
    out["green_towns"] = {c: {k: err(d, k) for k in ("tucson", "median")} | {"nothing": float(np.sqrt(np.mean(d.effect ** 2))),
                                                                              "desert": float(desert[c])}
                          for c, d in green.groupby("city")}
    m = e[e.cls == 23]
    out["medium_corr"], out["medium_n"] = float(np.corrcoef(m.desert, m.effect)[0, 1]), int(len(m))
    if n < 5:
        print(f"{n} green towns: inconclusive", out["green_towns"], "medium corr", round(out["medium_corr"], 2))
        return {**out, "passes": None}
    a, m, z = err(green, "tucson"), err(green, "median"), float(np.sqrt(np.mean(green.effect ** 2)))
    wins = int((by.tucson < by["median"]).sum())
    rng = np.random.default_rng(20261211)
    cities = by.index.values
    boot = np.mean([(lambda s: (by.loc[s].tucson.mean() < by.loc[s]["median"].mean()))(rng.choice(cities, n))
                    for _ in range(5000)])
    ok = (a < m and a < z, wins >= 2 * n / 3, boot >= 0.95)
    print(f"{n} green towns\n1 error Tucson {a:.2f}, median {m:.2f}, nothing {z:.2f} {ok[0]}\n"
          f"2 Tucson better in {wins}/{n} {ok[1]}\n3 resampled {boot:.3f} {ok[2]}\n{'PASS' if all(ok) else 'FAIL'}")
    return {**out, "error": a, "error_median": m, "error_nothing": z, "wins": wins, "boot": float(boot),
            "passes": all(ok), "green_desert": desert[desert >= GREEN].round(1).to_dict()}


if __name__ == "__main__":
    check()
