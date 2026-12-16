"""Two zone budget: Avra Valley and the city (urban and river zones merged).

Run with  python -m pipeline.two_zone_check . Built after the test,
December 16, 2026 (ticket 23). Results go to the ticket, not the publication.
Nothing is adopted and the engine is not changed.

RULE, fixed before the run (2026-12-16).

Why. The exhibit shows the water table under the city and in Avra Valley,
never the river zone on its own. The stand in (tenth revision) rises too much in
the urban zone (+10.2 ft against +5.0) and too little in the river zone (+9.2
against +15.7) over 2011 to 2024, and the urban to river flow sits near its
limit, so the fit trades water between two zones the data may not separate.
The user asked on 2026-12-16 to merge them.

Model. The budget of pipeline/budget.py with two zones, recharge and city.
The city's area and its inputs (every term) are the urban and river zones'
summed. Links: recharge to city, recharge to the rest of the basin, city to
the rest, each k (H_i - H_j) with no steady part. Parameters: specific yield
per zone, the three k, a constant n per zone (seven). Specific yield bounds:
the recharge zone's as before; the city's lower bound and starting value the
area weighted mean of the urban and river zones' 10th percentile and median;
upper bound 0.27. k bounds by the same stability rule; n within +-60,000 af a
year. Calibrated on 1985 to 2010 by least squares on yearly change, each zone
scaled by its standard deviation, as in budget.calibrate. Inputs: the tenth
revision's.

Measured series. Recharge zone as the stand in. City: in each year, the area
weighted mean of the urban series (weighted by area) and the river series
(weighted by reach), the stand in's two series, where both are present and not
flagged; missing otherwise. Measurement timing weights: the area weighted
mean of the two zones'.

Scored on 2011 to 2024. Criterion one: both zones beat "same as last year"
(the river zone counted since 2026-12-16 is part of the city here). Criterion
two: direction of total change in both zones. Criterion four: pumping and
recharge raised and lowered 10 percent in each zone, eight runs, each moving
its own zone the right way and the other no wrong way. Gravity for reference
only: the Tucson network's recharge intervals, and the city's from the urban
and river intervals combined by area (mean weighted by area, standard error
from the weighted errors). For a fair comparison the stand in's urban and
river yearly changes are combined by area and scored on the same city series,
so the effect of merging the series can be told from the effect of merging
the model.

Writes publication/generated/two_zone_scores.csv and two_zone_params.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2

from pipeline import budget as B, revision8_report as r8, revision10_report as r10  # noqa: E402
from pipeline import validation as V  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402

Z2 = ["recharge", "city"]
L2 = [("recharge", "city"), ("recharge", ""), ("city", "")]
CITY = ("urban", "river")


def merge_inputs(f):
    f = f.copy()
    f["zone"] = f.zone.replace({"urban": "city", "river": "city"})
    return f


def net(f, years, scale=None):
    x = f[f.zone.isin(Z2)].copy()
    kind = np.where(x.term == "pumping", "pumping", np.where(x.term.isin(V.RECHARGE_TERMS), "recharge", "other"))
    fac = np.ones(len(x))
    for (z, k), v in (scale or {}).items():
        fac[(x.zone.values == z) & (kind == k) & x.year.between(*V.TEST).values] = v
    x["v"] = x.af * fac * np.where(kind == "pumping", -1.0, 1.0)
    return x.pivot_table(index="year", columns="zone", values="v", aggfunc="sum").reindex(
        index=years, columns=Z2).fillna(0.0).values


def run(area, p, nm, years):
    sy, k, n = p[:2], p[2:5], p[5:7]
    H = np.zeros(2)
    zi = {z: i for i, z in enumerate(Z2)}
    out_dH, out_dS = np.zeros((len(years), 2)), np.zeros((len(years), 2))
    for t in range(len(years)):
        fin = np.zeros(2)
        for li, (a, b) in enumerate(L2):
            q = k[li] * (H[zi[a]] - (H[zi[b]] if b else 0.0))
            fin[zi[a]] -= q
            if b:
                fin[zi[b]] += q
        dS = nm[t] + fin + n
        dH = dS / (sy * area)
        H = H + dH
        out_dH[t], out_dS[t] = dH, dS
    return {"years": years, "dH": out_dH, "dS": out_dS}


def obs_eq(w, dH):
    prev = np.vstack([dH[:1], dH[:-1]])
    nxt = np.vstack([dH[1:], dH[-1:]])
    return w[:, 0] * prev + w[:, 1] * dH + w[:, 2] * nxt


def main():
    x, lv = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    a3 = {z: b["area_km2"][z] * B.ACRES_PER_KM2 for z in B.ZONES}
    wa = np.array([a3["urban"], a3["river"]]) / (a3["urban"] + a3["river"])
    area = np.array([a3["recharge"], a3["urban"] + a3["river"]])
    syt = b["sy"].set_index("zone")
    sy_lo = np.array([syt.loc["recharge", "p10"], wa @ syt.loc[list(CITY), "p10"].values])
    sy0 = np.array([syt.loc["recharge", "median"], wa @ syt.loc[list(CITY), "median"].values])
    w = np.array([b["weights"]["recharge"], wa[0] * np.array(b["weights"]["urban"])
                  + wa[1] * np.array(b["weights"]["river"])])

    o3 = V._observed(lv)
    city = (wa[0] * o3["urban"] + wa[1] * o3["river"])
    obs = pd.DataFrame({"recharge": o3["recharge"], "city": city})

    f10, _ = r10.corrected(full, r10.clearwater())
    f2 = merge_inputs(f10)
    years = np.arange(1940, V.TEST[1] + 1)
    nm = net(f2, years)
    cal = (years >= B.CAL[0]) & (years <= B.CAL[1])
    ob_cal = obs.reindex(years).values
    mask = cal[:, None] & ~np.isnan(ob_cal)
    scale = np.nanstd(np.where(mask, ob_cal, np.nan), axis=0)

    zi = {z: i for i, z in enumerate(Z2)}
    kmax = np.array([B.STABILITY / (1 / (sy_lo[zi[a]] * area[zi[a]]) + (1 / (sy_lo[zi[b_]] * area[zi[b_]]) if b_ else 0))
                     for a, b_ in L2])
    lo = np.r_[sy_lo, np.zeros(3), np.full(2, -B.N_MAX)]
    hi = np.r_[np.full(2, B.SY_MAX), kmax, np.full(2, B.N_MAX)]
    x0 = np.r_[sy0, np.full(3, 100.0), np.zeros(2)]

    # calibration sees only 1985 to 2010: residuals are masked to those years
    def resid(v):
        sim = obs_eq(w, run(area, v, nm, years)["dH"])
        return ((sim - np.nan_to_num(ob_cal)) / scale)[mask]

    fit = least_squares(resid, x0, bounds=(lo, hi),
                        x_scale=np.r_[np.full(2, 0.05), np.full(3, 500.0), np.full(2, 5000.0)])
    p = fit.x
    names = ["sy_recharge", "sy_city", "k_recharge_city", "k_recharge_rest", "k_city_rest", "n_recharge", "n_city"]
    on_bound = [nm_ for nm_, v, l, h in zip(names, p, lo, hi) if np.isclose(v, l, atol=1e-6 * max(1, abs(l)))
                or np.isclose(v, h, atol=1e-6 * max(1, abs(h)))]

    r = run(area, p, nm, years)
    sim = pd.DataFrame(obs_eq(w, r["dH"]), index=years, columns=Z2)

    def c1(o, s):
        yrs = [y for y in range(V.TEST[0], V.TEST[1] + 1)
               if y in o.index and y - 1 in o.index and not np.isnan(o[y]) and not np.isnan(o[y - 1])]
        return (float(np.sqrt(np.mean((o[yrs].values - s[yrs].values) ** 2))),
                float(np.sqrt(np.mean((o[yrs].values - o[[y - 1 for y in yrs]].values) ** 2))), len(yrs))

    def tot(o, s):
        yrs = [y for y in range(V.TEST[0], V.TEST[1] + 1) if y in o.index and not np.isnan(o[y])]
        return float(o[yrs].sum()), float(s[yrs].sum())

    # stand in (three zones), combined by area on the same city series
    s3, p7 = None, None
    sB = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, _ = B.calibrate(sB, lv, syt.loc[B.ZONES, "median"].values)
    run3 = V.simulate(sB, p7, f10)
    s3 = pd.DataFrame(B.observed_equivalent(sB, run3["dH"]), index=run3["years"], columns=B.ZONES)
    s3c = wa[0] * s3["urban"] + wa[1] * s3["river"]
    cal_cost3 = None

    rows = []
    for model, sims in (("two_zone", {"recharge": sim["recharge"], "city": sim["city"]}),
                        ("stand_in", {"recharge": s3["recharge"], "city": s3c})):
        for z in Z2:
            e, pe, n = c1(obs[z], sims[z])
            o, s = tot(obs[z], sims[z])
            rows.append({"model": model, "zone": z, "rmse": e, "persistence": pe, "years": n, "beats": e < pe,
                         "obs_total": o, "sim_total": s, "same_sign": np.sign(o) == np.sign(s)})
    res = pd.DataFrame(rows)

    # criterion four for the two zone model
    base = np.cumsum(run(area, p, nm, years)["dH"], axis=0)[-1]
    lev = []
    for z in Z2:
        for kind, up in (("pumping", -1), ("recharge", 1)):
            for fct in (1.1, 0.9):
                d = np.cumsum(run(area, p, net(f2, years, {(z, kind): fct}), years)["dH"], axis=0)[-1] - base
                want = up * (1 if fct > 1 else -1)
                own, other = d[zi[z]], d[1 - zi[z]]
                lev.append(bool(np.sign(own) == want and other * want >= -1e-9))

    # gravity for reference
    g = grav[grav.network == "tucson"]
    gz = []
    for (a, e), gg in g.groupby(["start", "end"]):
        gg = gg.set_index("zone")
        m = (years > a) & (years <= e)
        st = r["dS"][m].sum(axis=0) / area
        gz.append(((st[0] - gg.loc["recharge", "mean_ft"]) / gg.loc["recharge", "se_ft"]) ** 2)
        cm = wa @ gg.loc[list(CITY), "mean_ft"].values
        cse = np.sqrt((wa ** 2) @ (gg.loc[list(CITY), "se_ft"].values ** 2))
        gz.append(((st[1] - cm) / cse) ** 2)
    gstat, gcut = float(np.sum(gz)), float(chi2.ppf(V.CHI2_LEVEL, len(gz)))

    summary = {"cal_cost": float(fit.cost), "on_bound": on_bound, "c1": bool(res[res.model == "two_zone"].beats.all()),
               "c2": bool(res[res.model == "two_zone"].same_sign.all()), "c4": f"{sum(lev)} of {len(lev)}",
               "gravity": gstat, "gravity_cut": gcut, "params": dict(zip(names, map(float, p)))}
    res.to_csv(GENERATED / "two_zone_scores.csv", index=False, float_format="%.3f")
    (GENERATED / "two_zone_params.json").write_text(json.dumps(summary, indent=1))
    pd.set_option("display.width", 200)
    print(res.round(2).to_string())
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
