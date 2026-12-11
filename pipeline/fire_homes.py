"""Wildfire risk to homes: do homes near fires grow with homes at the wildland edge?

RULE, fixed 2026-12-11 before any sealed city's fires were read. Seen before
it: the nine development cities, where homes per fire grew 1.62 times and
homes next to wildland 1.58 times (geometric means).

Homes near a fire: housing units next to wildland (SILVIS) in the 2 km cell of
a fire of at least 10 acres and its eight neighbors, that year. Homes per fire
is their mean over a period's fires, 1992-2007 and 2008-2024.
Model: homes per fire grow in proportion to the city's homes next to wildland.
Against: homes per fire stay as they were.

Sealed: 2020 urban areas of 10,000 to 49,999 people in the three deserts
(growth_green2.cities) outside Texas, with a 10 km band, less every fire area
already used (larger place first). Counted with 5 fires in each period.
Pass, read once: mean absolute log error (1) lower than staying the same,
(2) lower in two thirds of the cities, (3) matched by growth shuffled between
cities under 5 percent of the time, (4) lower in 95 percent of resamplings.

RESULT (2026-12-11): FAIL. Error 0.809 against 0.932, 10 of 16 cities, shuffled
growth as good 35 percent of the time, better in 94.6 percent of resamplings.
Not used in the engine. These sealed cities are spent.

    python -I pipeline/fire_homes.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import fire_cities as C, fire_data as F, fire_dev_data as D  # noqa: E402

OUT = F.RAW / "homes_sealed.csv"


def places():
    from pipeline import greenness_data as G, growth_green2 as X2
    G.init()
    used = unary_union([F._project(shape(r["geometry"]), F.TO_ALBERS).buffer(F.BAND_M) for r in C.load()])
    out = {}
    got = [(n, F._project(shape(g), F.TO_ALBERS)) for n, g in X2.cities() if not n.endswith("TX")]
    for n, g in sorted(got, key=lambda x: -x[1].area):
        a = g.buffer(F.BAND_M).difference(used)
        if a.area > 50e6:
            out[n] = a
            used = used.union(a)
    return out


def build():
    from osgeo import ogr
    ogr.UseExceptions()
    P = places()
    for g in P.values():
        shapely.prepare(g)

    def which(x, y):
        w = np.full(len(x), None, object)
        for n, g in P.items():
            w[shapely.contains_xy(g, x, y)] = n
        return w
    H = {}
    for s in D.STATES:
        ds = ogr.Open(str(F.SILVIS / s / f"{s}_wui_block_1990_2020_change_v4.gdb"))
        xs, ys, vals = [], [], []
        for f in ds.GetLayer():
            c = f.GetGeometryRef().Centroid()
            xs.append(c.GetX())
            ys.append(c.GetY())
            vals.append([(f.GetField(f"HU{d}") or 0) if (f.GetField(f"WUICLASS{d}") or "").endswith(F.WUI_CLASSES) else 0
                         for d in F.DECADES])
        xs, ys, vals = np.array(xs), np.array(ys), np.array(vals, float)
        w = which(xs, ys)
        for i in np.where(w != None)[0]:  # noqa: E711
            k = (w[i], int(xs[i] // 2000), int(ys[i] // 2000))
            H[k] = H.get(k, 0) + vals[i]
    con = sqlite3.connect(f"file:{F.SQLITE}?mode=ro", uri=True)
    q = "select FIRE_YEAR, LATITUDE, LONGITUDE from Fires where FIRE_SIZE >= ? and STATE in (%s)" % ",".join("?" * len(D.STATES))
    d = pd.DataFrame(con.execute(q, (F.MIN_ACRES, *D.STATES)).fetchall(), columns=["year", "lat", "lon"])
    x, y = F.TO_ALBERS.transform(d.lon.values, d.lat.values)
    d["city"], d["ix"], d["iy"] = which(x, y), x // 2000, y // 2000
    d = d[d.city.notna()]
    at = lambda v, yr: float(np.interp(yr, F.DECADES, v))
    d["homes"] = [sum(at(H[k], r.year) for a in (-1, 0, 1) for b in (-1, 0, 1)
                      if (k := (r.city, int(r.ix) + a, int(r.iy) + b)) in H) for r in d.itertuples()]
    rows = []
    for n in P:
        tot = sum((v for k, v in H.items() if k[0] == n), np.zeros(4))
        g = d[d.city == n]
        e, l = g[g.year <= 2007], g[g.year >= 2008]
        rows.append({"city": n, "fires_e": len(e), "fires_l": len(l), "hpf_e": e.homes.mean(), "hpf_l": l.homes.mean(),
                     "wui_e": np.mean([at(tot, t) for t in range(1992, 2008)]),
                     "wui_l": np.mean([at(tot, t) for t in range(2008, 2025)])})
    r = pd.DataFrame(rows)
    r.to_csv(OUT, index=False)
    return r


def check() -> dict:
    r = pd.read_csv(OUT) if OUT.exists() else build()
    print(r.round(1).to_string())
    k = r[(r.fires_e >= 5) & (r.fires_l >= 5) & (r.hpf_e > 0) & (r.hpf_l > 0) & (r.wui_e > 0)].reset_index(drop=True)
    y, p = np.log(k.hpf_l / k.hpf_e).values, np.log(k.wui_l / k.wui_e).values
    a, z = np.abs(y - p), np.abs(y)
    rng = np.random.default_rng(20261211)
    fake = np.mean([np.abs(y - rng.permutation(p)).mean() <= a.mean() for _ in range(5000)])
    boot = np.mean([(a - z)[rng.integers(0, len(a), len(a))].mean() < 0 for _ in range(5000)])
    ok = (a.mean() < z.mean(), (a < z).sum() >= 2 * len(a) / 3, fake < 0.05, boot >= 0.95)
    print(k.assign(obs=np.exp(y), pred=np.exp(p))[["city", "fires_e", "fires_l", "obs", "pred"]].round(2).to_string())
    print(f"1 error {a.mean():.3f} vs {z.mean():.3f} {ok[0]}\n2 cities {(a < z).sum()}/{len(a)} {ok[1]}\n3 shuffled {fake:.3f} {ok[2]}\n"
          f"4 resampled {boot:.3f} {ok[3]}\n{'PASS' if all(ok) else 'FAIL'}")
    return {"cities": len(a), "wins": int((a < z).sum()), "error": float(a.mean()), "error_none": float(z.mean()),
            "shuffled": float(fake), "boot": float(boot), "passes": all(ok)}


if __name__ == "__main__":
    check()
