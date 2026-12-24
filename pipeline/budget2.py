"""Two zone budget, the stand in from 2026-12-16: Avra Valley (recharge) and the city.

The city is the urban and river zones of pipeline/budget.py merged: their
areas and every input summed, their measured series combined by area. Same
equations as budget.py with links recharge to city, recharge to the rest and
city to the rest, each k (H_i - H_j), and a constant n per zone. Calibrated on
1985 to 2010 only. The rule and its scores are in pipeline/two_zone_check.py
(rule commit 5e46006); fit() reproduces that calibration.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import least_squares

from pipeline import budget as B

ZONES = ["recharge", "city"]
LINKS = [("recharge", "city"), ("recharge", ""), ("city", "")]
NAMES = ["sy_recharge", "sy_city", "k_recharge_city", "k_recharge_rest", "k_city_rest", "n_recharge", "n_city"]
CITY_OF = {"recharge": 0, "urban": 1, "river": 1}  # three zone name -> budget zone


def merge(net3: np.ndarray) -> np.ndarray:
    """(years, 3) in budget.ZONES order -> (years, 2): recharge, urban + river."""
    i = {z: k for k, z in enumerate(B.ZONES)}
    return np.c_[net3[:, i["recharge"]], net3[:, i["urban"]] + net3[:, i["river"]]]


def run(area, p, net2, years, h0=None):
    """Step the budget; H is the change since 1940 (or since h0), feet."""
    p = np.asarray(p, float)
    sy, k, n = p[:2], p[2:5], p[5:7]
    zi = {z: i for i, z in enumerate(ZONES)}
    H = np.zeros(2) if h0 is None else np.asarray(h0, float).copy()
    out_H, out_dH, out_dS = (np.zeros((len(years), 2)) for _ in range(3))
    for t in range(len(years)):
        fin = np.zeros(2)
        for li, (a, b) in enumerate(LINKS):
            q = k[li] * (H[zi[a]] - (H[zi[b]] if b else 0.0))
            fin[zi[a]] -= q
            if b:
                fin[zi[b]] += q
        dS = net2[t] + fin + n
        dH = dS / (sy * np.asarray(area))
        H = H + dH
        out_H[t], out_dH[t], out_dS[t] = H, dH, dS
    return {"years": years, "H": out_H, "dH": out_dH, "dS": out_dS}


def fit(check=True):
    """Calibrate on 1985 to 2010 exactly as two_zone_check.py; returns params and setup."""
    from pipeline import revision8_report as r8, revision10_report as r10, revision12_report as r12
    from pipeline import validation as V, two_zone_check as tz
    from pipeline.paths import GENERATED
    x, lv = r8.levels7()
    b, full = x["b"], x["inputs"]
    a3 = {z: b["area_km2"][z] * B.ACRES_PER_KM2 for z in B.ZONES}
    wa = np.array([a3["urban"], a3["river"]]) / (a3["urban"] + a3["river"])
    area = np.array([a3["recharge"], a3["urban"] + a3["river"]])
    syt = b["sy"].set_index("zone")
    sy_lo = np.array([syt.loc["recharge", "p10"], wa @ syt.loc[["urban", "river"], "p10"].values])
    sy0 = np.array([syt.loc["recharge", "median"], wa @ syt.loc[["urban", "river"], "median"].values])
    w = np.array([b["weights"]["recharge"], wa[0] * np.array(b["weights"]["urban"])
                  + wa[1] * np.array(b["weights"]["river"])])
    o3 = V._observed(lv)
    obs = np.c_[o3["recharge"].values, (wa[0] * o3["urban"] + wa[1] * o3["river"]).values]
    years = np.arange(1940, V.TEST[1] + 1)
    import pandas as pd
    obs = pd.DataFrame(obs, index=o3.index, columns=ZONES).reindex(years).values
    f10, _ = r10.corrected(full, r10.clearwater())
    net2 = tz.net(tz.merge_inputs(f10), years)
    cal = (years >= B.CAL[0]) & (years <= B.CAL[1])
    mask = cal[:, None] & ~np.isnan(obs)
    scale = np.nanstd(np.where(mask, obs, np.nan), axis=0)
    zi = {z: i for i, z in enumerate(ZONES)}
    kmax = np.array([B.STABILITY / (1 / (sy_lo[zi[a]] * area[zi[a]]) + (1 / (sy_lo[zi[c]] * area[zi[c]]) if c else 0))
                     for a, c in LINKS])
    lo = np.r_[sy_lo, np.zeros(3), np.full(2, -B.N_MAX)]
    hi = np.r_[np.full(2, B.SY_MAX), kmax, np.full(2, B.N_MAX)]
    x0 = np.r_[sy0, np.full(3, 100.0), np.zeros(2)]
    setup = {"area": area, "weights": w, "inputs": f10, "years": years, "net2": net2, "obs": obs,
             "scale": scale, "mask": mask, "lo": lo, "hi": hi}
    p, cost = refit(setup, x0)
    if check:
        want = json.loads((GENERATED / "two_zone_params.json").read_text())["params"]
        assert np.allclose(p, [want[n] for n in NAMES], rtol=1e-6, atol=1e-6), "should equal two_zone_check's fit"
    # stand in inputs from 2026-12-23: the twelfth revision, Tucson Water's groundwater placed by its well
    # records. It changes 2011 to 2024 only, and the parameters stay as fitted above on the tenth's inputs:
    # the 2010 measurement gives 3 percent of its weight to 2011, so refitting would let a test year in.
    f12, _ = r12.corrected(f10, r12.by_zone())
    net12 = tz.net(tz.merge_inputs(f12), years)
    return {"p": p, "area": area, "weights": w, "inputs": f12, "inputs10": f10, "years": years, "net2": net12,
            "cost": cost, "setup": setup}


def refit(setup, x0, year_count=None):
    """Least squares on the calibration years; *year_count* (per year of setup["years"]) repeats years,
    as a bootstrap draws them (ticket 19). Returns the parameters and the cost."""
    s = setup
    c = np.ones(len(s["years"])) if year_count is None else np.asarray(year_count, float)
    rw = np.sqrt(c)[:, None] * np.ones((1, 2))

    def resid(v):
        sim = tz.obs_eq(s["weights"], run(s["area"], v, s["net2"], s["years"])["dH"])
        return ((sim - np.nan_to_num(s["obs"])) / s["scale"] * rw)[s["mask"]]

    from pipeline import two_zone_check as tz
    res = least_squares(resid, np.clip(x0, s["lo"], s["hi"]), bounds=(s["lo"], s["hi"]),
                        x_scale=np.r_[np.full(2, 0.05), np.full(3, 500.0), np.full(2, 5000.0)])
    return res.x, float(res.cost)
