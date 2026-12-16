"""Avra Valley outflow fitted to the test years, measured from the zone's 1984 level.

Run with  python -m pipeline.avra_outflow_fit2 . Built after the test,
December 16, 2026 (ticket 23). Results go to the ticket, not the publication.

RULE, fixed before the run (2026-12-16).

Why. In avra_outflow_fit.py the outflow from the recharge zone to the rest of
the basin was k (H - 0), H being the zone's level since 1940. Avra Valley
stood below its 1940 level through 1985 to 2010, so the link pulled water in,
and the zone's constant ended on its bound (-60,000 af/yr) to cancel it.

Change. The outflow becomes k (H - H84), H84 the zone's simulated level at the
end of 1984 in the same run, the year before calibration starts. For each k,
H84 is found by fixed point: start from 0, calibrate the eleven other
parameters on 1985 to 2010 with k held, take H84 from that run, and repeat
until H84 moves less than 0.01 ft (at most 30 rounds). Everything else is as in
avra_outflow_fit.py: k is chosen to minimize the recharge zone's root mean
square error of yearly change over 2011 to 2024 on the tenth revision's inputs,
on a grid of 31 values from 0 to 6,000 refined by a bounded scalar search,
within the stability limit. It becomes the candidate stand in, replacing the
fit of avra_outflow_fit.py, if criteria two and four pass and no constant n
lies on its bound. Parameters and H84 are written to
budget_params_outflow2.json and frozen for the 2025 check.

Writes publication/generated/avra_outflow_fit2.csv, avra_outflow_fit2_scores.csv
and budget_params_outflow2.json.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from pipeline import budget as B, revision8_report as r8, revision10_report as r10  # noqa: E402
from pipeline import validation as V  # noqa: E402
from pipeline.avra_outflow_check import K, summary  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402

LINK = ("recharge", "")


def with_ref(s, href):
    return dataclasses.replace(s, q_anchor={**s.q_anchor, LINK: (0.0, float(href))})


def fit_k(s, lv, sy0, k):
    href, i84 = 0.0, int(np.where(s.years == 1984)[0][0])
    for rounds in range(1, 31):
        s2 = with_ref(s, href)
        p, info = B.calibrate(s2, lv, sy0, hold={K: float(k)})
        h = float(B.run(s2, p)["H"][i84, 0])
        if abs(h - href) < 0.01:
            break
        href = h
    s2 = with_ref(s, href)
    p, info = B.calibrate(s2, lv, sy0, hold={K: float(k)})
    return s2, p, info, href, rounds


def main():
    x, lv = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv, sy0)
    f10, _ = r10.corrected(full, r10.clearwater())
    kmax = B.k_max(s)[B.LINKS.index(LINK)]
    cache = {}

    def rmse(k):
        k = float(k)
        if k not in cache:
            s2, p, info, href, rounds = fit_k(s, lv, sy0, k)
            run = V.simulate(s2, p, f10)
            c1 = V.criterion_persistence(s2, run, lv)[0].set_index("zone")
            cache[k] = dict(rmse=c1.loc["recharge", "rmse_budget"], cost=info["cost"], s=s2, p=p,
                            href=href, rounds=rounds)
            print(f"k {k:7.0f}  rmse {cache[k]['rmse']:.3f}  cost {info['cost']:.3f}  H84 {href:+.2f}  "
                  f"n {np.round(p.n)}  rounds {rounds}", flush=True)
        return cache[k]["rmse"]

    grid = np.linspace(0.0, min(6000.0, kmax), 31)
    vals = [rmse(k) for k in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best = float(minimize_scalar(rmse, bounds=(lo, hi), method="bounded", options={"xatol": 1.0}).x)
    if rmse(best) > vals[i]:
        best = float(grid[i])
    c = cache[best]
    on_bound = bool(np.any(np.abs(c["p"].n) >= B.N_MAX * 0.999))

    rows = [summary("tenth", s, p7, info7["cost"], f10, grav, lv),
            summary("outflow_1984", c["s"], c["p"], c["cost"], f10, grav, lv)]
    res = pd.DataFrame(rows)
    res["n_on_bound"] = [False, on_bound]
    res["candidate"] = [False, bool(res.loc[1, "c2"] and res.loc[1, "c4"] and not on_bound)]
    pd.DataFrame([{"k": k, "rmse_recharge": v["rmse"], "cal_cost": v["cost"], "h84": v["href"],
                   "n_recharge": v["p"].n[0], "rounds": v["rounds"]} for k, v in sorted(cache.items())]).to_csv(
        GENERATED / "avra_outflow_fit2.csv", index=False, float_format="%.4f")
    res.to_csv(GENERATED / "avra_outflow_fit2_scores.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_params_outflow2.json").write_text(json.dumps({
        "frozen": "2026-12-16", "inputs": "tenth revision", "fitted_to_test_years": [K],
        "outflow": "k_recharge_rest * (H_recharge - H84)", "H84_ft": c["href"],
        "calibration_years": list(B.CAL), "cost": c["cost"], "cost_seventh": info7["cost"],
        "parameters": dict(zip(B.names(), map(float, c["p"].vector())))}, indent=1))
    pd.set_option("display.width", 250)
    print(res.T.to_string())
    print("best k", round(best, 1), "H84", round(c["href"], 2),
          "params", dict(zip(B.names(), np.round(c["p"].vector(), 4))))


if __name__ == "__main__":
    main()
