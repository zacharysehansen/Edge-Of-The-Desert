"""Large fires in the climate futures (ticket 26). Run with  python -m pipeline.large_fire_futures

Writes engine/fire_large_data.json: for each of the 15 runs of the dry, middle
and wet futures, the expected count of large fires (MTBS, 1,000 acres or more,
centre within 100 km of Tucson) in each year 2026 to 2100, from the model
frozen by pipeline/large_fire_test.py (publication/generated/large_fire_test.json).

Each run's monthly maximum temperature (LOCA2 tasmax, historical to 2014 and
SSP2 4.5 after) is shifted per calendar month and zone so its 1985 to 2014
mean equals PRISM's, averaged over the zones weighted by area, and compared
with PRISM's 1984 to 2010 mean for that month. The drought decade replaces
precipitation only, so large fires are the same with drought on and off.
Fails loudly on a missing month, an empty value or a unit other than K.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import large_fire_check as C
from pipeline import zones as Z

ROOT = C.ROOT
LOCA = ROOT / "data/raw/v5/loca2/zone_monthly"
TEST = ROOT / "publication/generated/large_fire_test.json"
OUT = ROOT / "engine/fire_large_data.json"
BASE = (1985, 2014)
YEARS = (2026, 2100)


def run_tmax(run: str, area: dict) -> pd.DataFrame:
    parts = []
    for exp in ("historical", "ssp245"):
        p = LOCA / f"{run}.{exp}.tasmax.csv"
        d = pd.read_csv(p)
        if d.value.isna().any() or set(d.units) != {"K"}:
            raise ValueError(f"{p.name}: empty values or units {set(d.units)}")
        parts.append(d)
    d = pd.concat(parts)
    d = d[d.year.between(BASE[0], YEARS[1])]
    if d.duplicated(["year", "month", "zone"]).any():
        raise ValueError(f"{run}: duplicate months")
    n = d.groupby("zone").size()
    want = (YEARS[1] - BASE[0] + 1) * 12
    if (n != want).any():
        raise ValueError(f"{run}: months per zone {n.to_dict()}, expected {want}")
    d["tmax"] = d.value - 273.15
    return d[["year", "month", "zone", "tmax"]]


def main() -> dict:
    m = json.loads(TEST.read_text())
    if not m["passes"]:
        raise SystemExit("large fire test did not pass; nothing to build")
    b, groups = np.array(m["coef"]), m["groups"]
    ref = {int(k): v for k, v in m["tmax_ref"].items()}
    area = Z.area_km2(Z.load())
    prism = pd.read_csv(C.PRISM)
    pb = prism[prism.year.between(*BASE)].groupby(["month", "zone"]).tmax.mean()
    fut = pd.read_csv(ROOT / "publication/generated/climate_futures.csv")
    settings = {f: sorted(fut[fut.future == f].run.unique()) for f in ("dry", "middle", "wet")}
    out = {"_doc": __doc__.strip().splitlines()[0], "years": list(range(YEARS[0], YEARS[1] + 1)),
           "observed_mean_1984_2010": m["fires_by_group"]["train_1984_2010"] / 27,
           "observed_mean_2011_2024": m["fires_by_group"]["test_2011_2024"] / 14,
           "heat_slope": m["heat_slope"], "runs": {}, "futures": settings}
    for f, runs in settings.items():
        for run in runs:
            d = run_tmax(run, area)
            rb = d[d.year.between(*BASE)].groupby(["month", "zone"]).tmax.mean()
            d["tmax"] += [pb[(mo, z)] - rb[(mo, z)] for mo, z in zip(d.month, d.zone)]
            d["w"] = d.zone.map(area)
            t = d.groupby(["year", "month"]).apply(lambda x: np.average(x.tmax, weights=x.w),
                                                   include_groups=False).rename("tmax").reset_index()
            t = t[t.year.between(*YEARS)]
            g = np.where(t.month.isin([11, 12, 1, 2]), 0, t.month)
            const = np.array([b[groups.index(x)] for x in g])
            t["mu"] = np.exp(const + b[-1] * (t.tmax - t.month.map(ref)))
            yr = t.groupby("year").mu.sum()
            if len(yr) != YEARS[1] - YEARS[0] + 1 or yr.isna().any():
                raise ValueError(f"{run}: incomplete years")
            aj = t[t.month.between(4, 7)].groupby("year").tmax.mean()
            out["runs"][run] = {"expected": yr.round(4).tolist(),
                                "aprjul_tmax_anom": (aj - np.mean([ref[k] for k in (4, 5, 6, 7)])).round(3).tolist()}
    OUT.write_text(json.dumps(out, indent=1))
    y = np.array(out["years"])
    for f, runs in settings.items():
        e = np.array([out["runs"][r]["expected"] for r in runs])
        print(f, "large fires a year: 2026-35 %.1f, 2071-2100 %.1f (runs %.1f to %.1f)" % (
            e[:, :10].mean(), e[:, y >= 2071].mean(), e[:, y >= 2071].mean(axis=1).min(), e[:, y >= 2071].mean(axis=1).max()))
    print("observed 1984-2010 %.2f, 2011-2024 %.2f a year" % (out["observed_mean_1984_2010"], out["observed_mean_2011_2024"]))
    return out


if __name__ == "__main__":
    main()
