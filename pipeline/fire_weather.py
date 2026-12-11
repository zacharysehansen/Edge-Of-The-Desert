"""Wildfire and winter rain in desert towns never used for it (wildfire revision).

Since December 11, 2026 the town's wildfire moves only with the previous
winter's rain (and buffelgrass), through the frozen cell model's rain slopes.
Fires grow as (rain over its mean) to the power 1.34 on shrub and grass, which
carry most of a desert town's expected fires.

RULE, fixed 2026-12-11 before any town's yearly fires were set beside rain.
The towns are the fire areas of pipeline/fire_homes.py (2020 urban areas of
10,000 to 49,999 people in the three deserts outside Texas, with 10 km around
them, less every fire area used before). Their fires were counted there only
as totals for 1992 to 2007 and 2008 to 2024.

Data. Fires of at least 10 acres (FPA FOD) by town and year, 1992 to 2024.
Winter rain, November to April before the fire year, gridMET over the fire area.
Towns with at least 10 fires in all.

Model. A town's expected fires in a year are its mean over 1992 to 2024 times
(rain over its mean) ** 1.34, scaled so the town's expected total equals its
count. Against: the town's mean every year.

Pass, read once, all four:
  1. pooled over towns, the error (rms) of the yearly change in fires is below
     that of no change
  2. pooled Poisson deviance of the yearly counts below that of the town's mean
  3. resampling towns, 2 holds at least 95 percent of the time
  4. rain shuffled among a town's years does as well on 2 under 5 percent of the time

RESULT (2026-12-11): FAIL on marks 1 to 3 (rain does beat shuffled rain). The rule
left out the engine's shrink of 0.5 (engine/fire_data.json); engine_form() scores
the engine's own form after the test, as a second look.

    python -I pipeline/fire_weather.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import fire_data as F, fire_dev_data as D, fire_homes as H  # noqa: E402

OUT = F.RAW / "weather_towns.csv"
MIN_FIRES = 10


def build() -> pd.DataFrame:
    import ee
    from shapely.geometry import mapping
    P = H.places()
    for g in P.values():
        shapely.prepare(g)
    con = sqlite3.connect(f"file:{F.SQLITE}?mode=ro", uri=True)
    q = "select FIRE_YEAR, LATITUDE, LONGITUDE from Fires where FIRE_SIZE >= ? and STATE in (%s)" % ",".join("?" * len(D.STATES))
    d = pd.DataFrame(con.execute(q, (F.MIN_ACRES, *D.STATES)).fetchall(), columns=["year", "lat", "lon"])
    x, y = F.TO_ALBERS.transform(d.lon.values, d.lat.values)
    d["town"] = None
    for n, g in P.items():
        d.loc[shapely.contains_xy(g, x, y), "town"] = n
    counts = d[d.town.notna()].groupby(["town", "year"]).size()
    ee.Initialize(project="edge-of-the-dessert")
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(mapping(F._project(g.simplify(100), F.TO_LONLAT))), {"town": n})
                               for n, g in P.items()])
    gm = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET").select("pr")
    rows = []
    for yr in F.YEARS:
        img = gm.filterDate(f"{yr - 1}-11-01", f"{yr}-05-01").sum().rename("winter_pr")
        r = img.reduceRegions(fc, ee.Reducer.mean(), 4000).getInfo()
        rows += [{"town": f["properties"]["town"], "year": yr, "winter_pr": f["properties"].get("mean")} for f in r["features"]]
    t = pd.DataFrame(rows)
    t["fires"] = [counts.get((a, b), 0) for a, b in zip(t.town, t.year)]
    t.to_csv(OUT, index=False)
    return t


def deviance(y, mu) -> float:
    mu = np.maximum(mu, 1e-12)
    return float(2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu)))


def expected(t: pd.DataFrame, b: float, rain=None) -> np.ndarray:
    r = t.winter_pr.values if rain is None else rain
    w = (r / t.groupby("town").winter_pr.transform("mean").values) ** b
    return t.groupby("town").fires.transform("sum").values * w / pd.Series(w).groupby(t.town.values).transform("sum").values


def check() -> dict:
    b = json.loads((ROOT / "engine/fire_cells_model.json").read_text())["rain"]["fine"]
    t = pd.read_csv(OUT) if OUT.exists() else build()
    t = t[t.groupby("town").fires.transform("sum") >= MIN_FIRES].sort_values(["town", "year"]).reset_index(drop=True)
    mu = expected(t, b)
    flat = t.groupby("town").fires.transform("mean").values
    dy = t.groupby("town").fires.diff().values
    dm = pd.Series(mu).groupby(t.town.values).diff().values
    k = ~np.isnan(dy)
    ch, chn = float(np.sqrt(np.mean((dy - dm)[k] ** 2))), float(np.sqrt(np.mean(dy[k] ** 2)))
    dv, dvn = deviance(t.fires.values, mu), deviance(t.fires.values, flat)
    towns = t.town.unique()
    per = pd.DataFrame({"town": t.town, "m": [deviance(np.array([a]), np.array([c])) for a, c in zip(t.fires, mu)],
                        "n": [deviance(np.array([a]), np.array([c])) for a, c in zip(t.fires, flat)]}).groupby("town").sum()
    rng = np.random.default_rng(20261211)
    boot = np.mean([(lambda s: per.loc[s].m.sum() < per.loc[s].n.sum())(rng.choice(towns, len(towns))) for _ in range(5000)])
    fake = []
    for _ in range(2000):
        sh = t.groupby("town").winter_pr.transform(lambda v: rng.permutation(v.values)).values
        fake.append(deviance(t.fires.values, expected(t, b, sh)) <= dv)
    ok = (ch < chn, dv < dvn, boot >= 0.95, np.mean(fake) < 0.05)
    print(f"{len(towns)} towns, {int(t.fires.sum())} fires, slope {b:.2f}")
    print(f"1 yearly change {ch:.3f} vs no change {chn:.3f} {ok[0]}\n2 deviance {dv:.1f} vs town mean {dvn:.1f} {ok[1]}\n"
          f"3 resampled {boot:.3f} {ok[2]}\n4 shuffled {np.mean(fake):.3f} {ok[3]}\n{'PASS' if all(ok) else 'FAIL'}")
    better = int((per.m < per.n).sum())
    return {"towns": len(towns), "fires": int(t.fires.sum()), "slope": b, "change": ch, "change_none": chn,
            "deviance": dv, "deviance_none": dvn, "boot": float(boot), "shuffled": float(np.mean(fake)),
            "better": better, "passes": all(ok)}


def engine_form() -> dict:
    """After the test: the engine's form, the town's mean times 1 + shrink x (rain model over mean - 1)."""
    d = json.loads((ROOT / "engine/fire_data.json").read_text())
    t = pd.read_csv(OUT)
    t = t[t.groupby("town").fires.transform("sum") >= MIN_FIRES].sort_values(["town", "year"]).reset_index(drop=True)
    flat = t.groupby("town").fires.transform("mean").values
    mu = flat * (1 + d["shrink"] * (expected(t, d["rain"]["fine"]) / flat - 1))
    dy = t.groupby("town").fires.diff().values
    dm = pd.Series(mu).groupby(t.town.values).diff().values
    k = ~np.isnan(dy)
    out = {"shrink": d["shrink"], "change": float(np.sqrt(np.mean((dy - dm)[k] ** 2))),
           "change_none": float(np.sqrt(np.mean(dy[k] ** 2))),
           "deviance": deviance(t.fires.values, mu), "deviance_none": deviance(t.fires.values, flat)}
    print("engine form:", {k: round(v, 3) for k, v in out.items()})
    return out


if __name__ == "__main__":
    check()
    engine_form()
