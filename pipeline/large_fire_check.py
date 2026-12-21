"""Large fires around Tucson: do heat and season matter, as in v4? (decides whether to build a large fire output)

Run with  python -m pipeline.large_fire_check

RULE, fixed before the run (2026-12-21).

Why. v5's wildfire output counts fires of at least 10 acres within 10 km of
the town, and found no link with heat in fire season. v4 modeled large fires
(MTBS, at least 1,000 acres) month by month across eight counties and found
temperature among its strongest inputs, but most of that is the season (June
is both hot and the peak fire month). The user wants the exhibit to speak to
large fires, with the season as an input (2026-12-21). This check asks, on the
calibration years only, whether heat adds anything beyond the season and the
previous winter's rain.

Data. MTBS fire occurrence points (data/raw/wildfire/mtbs), incident types
Wildfire and Wildland Fire Use as in v4, ignition 1984 to 2010, centre within
100 km of Tucson (32.22 N, 110.97 W), which takes in the Santa Catalina,
Rincon, Santa Rita, Tucson, Baboquivari and Galiuro ranges. Climate: PRISM
monthly precipitation, mean daily maximum temperature and maximum vapor
pressure deficit (data/raw/v5/prism_zone_monthly.csv), the mean of the three
zones weighted by area, the same series the climate futures are corrected to.
The 2011 to 2025 fires are not read.

Inputs. Winter rain: November of the year before to March, as the logarithm of
its ratio to the 1984 to 2010 mean. Fire season heat: April to July mean daily
maximum temperature less its 1984 to 2010 mean (degrees C); and, separately,
April to July maximum vapor pressure deficit less its mean (hPa).

Models. Poisson regressions with a log link and standard errors scaled by the
Pearson dispersion (quasi Poisson), fitted by iteratively reweighted least
squares.
(Y) Yearly count of large fires ~ winter rain + heat, once with temperature,
    once with vapor pressure deficit.
(M) Monthly count ~ a constant for each calendar month (the season) + that
    month's maximum temperature less the 1984 to 2010 mean for that calendar
    month + winter rain. Months November to February are pooled into one
    constant, since they hold almost no large fires.
(A) As (Y), with the yearly burned acres instead of the count, on the
    logarithm of acres plus one, by least squares.

Reading. Heat is linked if its slope is positive and at least twice its
standard error in (Y) with temperature or with vapor pressure deficit, and in
(M). If so, a large fire output with season and heat is built and tested on
2011 to 2025 against the 1984 to 2010 mean for each month. If not, a large fire
output would rest on season and winter rain alone, and the user decides whether
that is worth building. Either way the result goes to ticket 26.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import zones as Z

ROOT = Path(__file__).resolve().parents[1]
MTBS = ROOT / "data/raw/wildfire/mtbs/mtbs_FODpoints_DD.shp"
PRISM = ROOT / "data/raw/v5/prism_zone_monthly.csv"
CENTER = (32.22, -110.97)
RADIUS_KM = 100.0
YEARS = (1984, 2010)
TYPES = ("Wildfire", "Wildland Fire Use")


def fires() -> pd.DataFrame:
    from osgeo import ogr
    ds = ogr.Open(str(MTBS))
    rows = [{k: f.GetField(k) for k in ("event_id", "incid_type", "ig_date", "burnbndac", "burnbndlat", "burnbndlon")}
            for f in ds.GetLayer()]
    d = pd.DataFrame(rows)
    if d.event_id.duplicated().any():
        raise ValueError("duplicate MTBS event ids")
    d = d[d.event_id.str.startswith("AZ") & d.incid_type.isin(TYPES)].copy()
    for c in ("burnbndac", "burnbndlat", "burnbndlon"):
        d[c] = pd.to_numeric(d[c], errors="raise")
    d["ig"] = pd.to_datetime(d.ig_date, errors="raise")
    lat0, lon0 = CENTER
    d["km"] = np.hypot((d.burnbndlat - lat0) * 111.0, (d.burnbndlon - lon0) * 111.0 * np.cos(np.radians(lat0)))
    d = d[(d.km <= RADIUS_KM) & d.ig.dt.year.between(*YEARS)]  # 2011 on stays sealed
    if d.empty or (d.burnbndac <= 0).any():
        raise ValueError("no fires, or a fire with no area")
    return d.assign(year=d.ig.dt.year, month=d.ig.dt.month)


def climate() -> pd.DataFrame:
    p = pd.read_csv(PRISM)
    if p[["ppt", "tmax", "vpdmax"]].isna().any().any():
        raise ValueError("empty PRISM values")
    area = Z.area_km2(Z.load())
    p["w"] = p.zone.map(area)
    g = p.groupby(["year", "month"]).apply(
        lambda x: pd.Series({k: np.average(x[k], weights=x.w) for k in ("ppt", "tmax", "vpdmax")}),
        include_groups=False).reset_index()
    return g


def irls(X: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray, float]:
    """Poisson regression, log link; standard errors scaled by the Pearson dispersion."""
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.mean(), 1e-6))
    for _ in range(iters):
        mu = np.exp(X @ b)
        z = X @ b + (y - mu) / mu
        W = mu
        nb = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        if np.max(np.abs(nb - b)) < 1e-10:
            b = nb
            break
        b = nb
    mu = np.exp(X @ b)
    disp = max(float(np.sum((y - mu) ** 2 / mu) / (len(y) - X.shape[1])), 1.0)
    cov = np.linalg.inv(X.T @ (mu[:, None] * X)) * disp
    return b, np.sqrt(np.diag(cov)), disp


def main() -> dict:
    f, c = fires(), climate()
    yrs = np.arange(YEARS[0], YEARS[1] + 1)
    c["wyear"] = np.where(c.month >= 11, c.year + 1, c.year)
    win = c[c.month.isin([11, 12, 1, 2, 3])].groupby("wyear").ppt.sum()
    season = c[c.month.isin([4, 5, 6, 7])].groupby("year")[["tmax", "vpdmax"]].mean()
    win_y = np.log(win.reindex(yrs) / win.reindex(yrs).mean())
    t_y = season.tmax.reindex(yrs) - season.tmax.reindex(yrs).mean()
    v_y = season.vpdmax.reindex(yrs) - season.vpdmax.reindex(yrs).mean()
    if win_y.isna().any() or t_y.isna().any():
        raise ValueError("missing climate years")
    count = f.groupby("year").size().reindex(yrs, fill_value=0).values.astype(float)
    acres = f.groupby("year").burnbndac.sum().reindex(yrs, fill_value=0).values
    out = {"fires": int(len(f)), "years": [int(yrs[0]), int(yrs[-1])], "radius_km": RADIUS_KM}
    for name, heat in (("tmax", t_y), ("vpdmax", v_y)):
        X = np.c_[np.ones(len(yrs)), win_y.values, heat.values]
        b, se, disp = irls(X, count)
        out[f"Y_{name}"] = {"winter_rain": [b[1], se[1]], "heat": [b[2], se[2]], "dispersion": disp}
        ya = np.log1p(acres)
        beta, res, *_ = np.linalg.lstsq(X, ya, rcond=None)
        s2 = float(np.sum((ya - X @ beta) ** 2) / (len(yrs) - 3))
        sa = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s2)
        out[f"A_{name}"] = {"winter_rain": [beta[1], sa[1]], "heat": [beta[2], sa[2]]}
    # monthly with season
    m = c[c.year.between(*YEARS)].copy()
    m["tanom"] = m.tmax - m.groupby("month").tmax.transform("mean")
    m["win"] = m.year.map(win_y)
    cnt = f.groupby(["year", "month"]).size()
    m["n"] = [cnt.get((y, mo), 0) for y, mo in zip(m.year, m.month)]
    mgroup = np.where(m.month.isin([11, 12, 1, 2]), 0, m.month)
    groups = sorted(set(mgroup))
    D = np.array([[1.0 if g == gg else 0.0 for gg in groups] for g in mgroup])
    X = np.c_[D, m.tanom.values, m.win.values]
    b, se, disp = irls(X, m.n.values.astype(float))
    out["M"] = {"heat": [b[-2], se[-2]], "winter_rain": [b[-1], se[-1]], "dispersion": disp,
                "season": {int(g) if g else "Nov-Feb": float(np.exp(b[i]) * len(yrs) / len(yrs)) for i, g in enumerate(groups)}}
    linked = lambda r: r[0] > 0 and r[0] >= 2 * r[1]
    out["heat_linked"] = bool((linked(out["Y_tmax"]["heat"]) or linked(out["Y_vpdmax"]["heat"])) and linked(out["M"]["heat"]))
    out = json.loads(json.dumps(out, default=float))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
