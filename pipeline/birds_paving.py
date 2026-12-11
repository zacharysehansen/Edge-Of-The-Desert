"""Native birds against paving (bird revision).

RULE, fixed 2026-12-11 before any checklist of the sealed places was counted.

Development: the six cities' checklists, as in birds_report. The number of
native species on a checklist, Poisson with a log link: effort (log duration,
distance, log observers, hour, day, year), water within 500 m, and the percent
of ground paved within 500 m (Annual NLCD, nearest of 2005, 2013 and 2021).
Fitted city by city, each location weighted by the square root of its
checklists; the paving slope used is the mean of the six.

Sealed: smaller urban areas (10,000 people and up) in the same six counties,
with 2 km around them, less everything within 2 km of the six cities. Effort
as fitted, the place's own level, with and without the paving slope. A place
counts with 10 locations and 100 checklists. Compared on location means,
weighted by the square root of checklists. Pass, read once:
  1. pooled squared error (log species) lower with paving than without
  2. the same in two thirds of the places
  3. paving shuffled among a place's locations does as well under 5 percent of the time
  4. resampling locations, better at least 95 percent of the time

    python -I pipeline/birds_paving.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import contains_xy
from shapely.geometry import shape
from sklearn.linear_model import PoissonRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import birds_data as B, birds_report as R, greenness_data as G, urban_areas  # noqa: E402

EFFORT = ["ld", "dist", "lo", "h", "doy1", "doy2", "yr"]


def effort(q):
    d = q.doy / 100
    return pd.DataFrame({"ld": np.log(q.duration_min), "dist": q.distance_km, "lo": np.log(q.observers),
                         "h": q.hour, "doy1": d, "doy2": d ** 2, "yr": (q.year - 2015) / 10}, index=q.index)


def paved(q):
    return np.where(q.year < 2009, q.imp2005, np.where(q.year < 2017, q.imp2013, q.imp2021)) / 10


def pull_paving(loc):
    import ee
    G.init()
    imp = lambda y: (ee.ImageCollection(G.IMPERVIOUS).filter(ee.Filter.stringContains("system:index", f"_{y}_"))
                     .first().select(0).rename(f"imp{y}"))
    img = ee.Image.cat([imp(y) for y in (2005, 2013, 2021)])
    out = []
    for s in range(0, len(loc), 400):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(500), {"i": int(i)})
                                   for i, r in loc.iloc[s:s + 400].iterrows()])
        out += [f["properties"] for f in img.reduceRegions(fc, ee.Reducer.mean(), 30, tileScale=4).getInfo()["features"]]
    return loc.join(pd.DataFrame(out).set_index("i"))


def sealed_checklists():
    """Checklists in the smaller places, by the same filters (birds_data.checklists with another outline)."""
    import pipeline.growth_green2 as X2
    G.init()
    c = json.loads((ROOT / "data/raw/v5/wildfire/fire_cities.json").read_text())
    six = [B._proj(shape(f["geometry"])).buffer(4000) for f in urban_areas.load()["features"]]
    from shapely.ops import unary_union
    six = unary_union(six)
    names = {f["properties"]["city"] for f in urban_areas.load()["features"]}
    places = [(x["name"], x["geometry"]) for x in c if x["name"] not in names] + X2.cities()
    real = urban_areas.load
    parts = []
    try:
        for name, geom in places:
            g = B._proj(shape(geom)).buffer(2000).difference(six)
            if g.is_empty:
                continue
            parts.append((name, g))
        # read the files once: an outline covering all the places, for every county
        whole = unary_union([g for _, g in parts])
        from shapely.ops import transform
        from pyproj import Transformer
        back = Transformer.from_crs(5070, 4326, always_xy=True)
        outline = {"type": "FeatureCollection", "features": [
            {"properties": {"city": n}, "geometry": transform(back.transform, whole).__geo_interface__} for n in names]}
        urban_areas.load = lambda: outline
        pad, B.BUFFER_UA_M = B.BUFFER_UA_M, 0
        ck = B.checklists()
        B.BUFFER_UA_M = pad
    finally:
        urban_areas.load = real
    x, y = B.TO_M.transform(ck.lon.values, ck.lat.values)
    ck["place"] = None
    for name, g in parts:
        ck.loc[contains_xy(g, x, y), "place"] = name
    return ck[ck.place.notna()].reset_index(drop=True)


def main():
    ck, _, sets, _ = R.table()
    la = pd.read_csv(B.OUT / "location_land.csv")[["city", "locality", "imp2005", "imp2013", "imp2021"]]
    ck = ck.merge(la, on=["city", "locality"]).reset_index(drop=True)
    betas, effs = {}, []
    for c, q in ck.groupby("city"):
        X = effort(q).assign(water=q.water, imp=paved(q))
        w = 1 / np.sqrt(q.groupby("locality").locality.transform("size"))
        m = PoissonRegressor(alpha=1e-6, max_iter=3000).fit(X, q.n_all, sample_weight=w)
        b = dict(zip(X, m.coef_))
        betas[c] = b["imp"]
        effs.append(b)
    slope = float(np.mean(list(betas.values())))
    eff = pd.DataFrame(effs).mean()[EFFORT]
    print("paving slope per 10 points:", {k: round(v, 3) for k, v in betas.items()}, "mean", round(slope, 4))
    (B.OUT / "paving_slope.json").write_text(json.dumps({"per_10_points": slope, "cities": betas}))

    cache = B.OUT / "paving_sealed.csv"
    if cache.exists():
        s = pd.read_csv(cache)
    else:
        s = sealed_checklists()
        loc = s.groupby(["place", "locality"], as_index=False)[["lat", "lon"]].mean()
        s = s.merge(pull_paving(loc).drop(columns=["lat", "lon"]), on=["place", "locality"])
        ct = B.counts(set(s.checklist))
        n = ct[ct.species.isin(sets["all"])].groupby("checklist").size()
        s["n"] = s.checklist.map(n).fillna(0)
        s.drop(columns=[c for c in ("geometry",) if c in s]).to_csv(cache, index=False)  # checklist level, stays in data/raw
    s["e"] = effort(s)[EFFORT].values @ eff.values
    s["imp"] = paved(s)
    L = s.groupby(["place", "locality"]).agg(n=("n", "sum"), ex=("e", lambda v: np.exp(v).sum()), imp=("imp", "mean"),
                                           k=("n", "size")).reset_index()
    L["y"] = np.log((L.n + 0.5) / L.ex)
    L["w"] = np.sqrt(L.k)
    keep = L.groupby("place").agg(a=("k", "size"), b=("k", "sum"))
    L = L[L.place.isin(keep[(keep.a >= 10) & (keep.b >= 100)].index)].dropna().reset_index(drop=True)

    def gain(imp, w=L.w.values, rows=None):
        """Weighted squared error without paving less with it, per location."""
        d = L if rows is None else L.iloc[rows]
        w = d.w.values
        g = d.place.values
        mean = lambda v: pd.Series(v * w).groupby(g).transform("sum").values / pd.Series(w).groupby(g).transform("sum").values
        p = slope * imp
        r0 = d.y.values - mean(d.y.values)
        r1 = r0 - (p - mean(p))
        return w * (r0 ** 2 - r1 ** 2), w * r0 ** 2, w * r1 ** 2
    g, r0, r1 = gain(L.imp.values)
    t = pd.DataFrame({"place": L.place, "g": g, "r0": r0, "r1": r1, "imp": L.imp}).groupby("place").agg(
        locations=("g", "size"), without=("r0", "sum"), with_paving=("r1", "sum"), gain=("g", "sum"), imp_sd=("imp", "std"))
    print(t.round(3).to_string())
    rng = np.random.default_rng(20261211)
    fake = []
    for _ in range(2000):
        sh = L.groupby("place").imp.transform(lambda v: rng.permutation(v.values)).values
        fake.append(gain(sh)[0].sum() >= g.sum())
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(L), len(L))
        boot.append(gain(L.imp.values[i], rows=i)[0].sum() > 0)
    wins = int((t.gain > 0).sum())
    ok = (r1.sum() < r0.sum(), wins >= 2 * len(t) / 3, np.mean(fake) < 0.05, np.mean(boot) >= 0.95)
    print(f"{len(L)} locations\n1 error {r1.sum():.1f} vs {r0.sum():.1f} {ok[0]}\n2 places {wins}/{len(t)} {ok[1]}\n"
          f"3 shuffled {np.mean(fake):.3f} {ok[2]}\n4 resampled {np.mean(boot):.3f} {ok[3]}\n{'PASS' if all(ok) else 'FAIL'}")
    return {"slope": slope, "cities": betas, "locations": len(L), "places": len(t), "wins": wins, "error": float(r1.sum()),
            "error_none": float(r0.sum()), "shuffled": float(np.mean(fake)), "boot": float(np.mean(boot)), "passes": all(ok)}


if __name__ == "__main__":
    main()
