"""Avra Valley outflow from a fixed 1984 level, fitted to the test years.

Run with  python -m pipeline.avra_outflow_fit3 . Built after the test,
December 16, 2026 (ticket 23). Results go to the ticket, not the publication.

RULE, fixed before the run (2026-12-16).

Why. avra_outflow_fit2.py measured the outflow from the zone's level at the end
of 1984 in the same run, found by repeating the fit. That did not converge
within 30 rounds (the level ran to about -500 ft), so it failed its own rule
and is not used.

Change. The reference H84 is fixed once, before any fit: the recharge zone's
level at the end of 1984 in the seventh revision's run (its parameters, the
calibration inputs), which has no outflow. The outflow is
k (H - H84). Everything else is as in avra_outflow_fit2.py: for each k the
eleven other parameters are calibrated on 1985 to 2010 with k held; k minimizes
the recharge zone's root mean square error of yearly change over 2011 to 2024
on the tenth revision's inputs, on a grid of 31 values from 0 to 6,000 refined
by a bounded scalar search. It becomes the candidate stand in, replacing the
fit of avra_outflow_fit.py, if criteria two and four pass and no constant n
lies on its bound. Frozen in budget_params_outflow3.json for the 2025 check.

Writes publication/generated/avra_outflow_fit3.csv, avra_outflow_fit3_scores.csv
and budget_params_outflow3.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from pipeline import budget as B, revision8_report as r8, revision10_report as r10  # noqa: E402
from pipeline import validation as V  # noqa: E402
from pipeline.avra_outflow_check import K, summary  # noqa: E402
from pipeline.avra_outflow_fit2 import LINK, with_ref  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402


def main():
    x, lv = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv, sy0)
    h84 = float(B.run(s, p7)["H"][int(np.where(s.years == 1984)[0][0]), 0])
    print("H84", round(h84, 2), flush=True)
    sr = with_ref(s, h84)
    f10, _ = r10.corrected(full, r10.clearwater())
    kmax = B.k_max(s)[B.LINKS.index(LINK)]
    cache = {}

    def rmse(k):
        k = float(k)
        if k not in cache:
            p, info = B.calibrate(sr, lv, sy0, hold={K: k})
            run = V.simulate(sr, p, f10)
            c1 = V.criterion_persistence(sr, run, lv)[0].set_index("zone")
            cache[k] = dict(rmse=c1.loc["recharge", "rmse_budget"], cost=info["cost"], p=p)
            print(f"k {k:7.0f}  rmse {cache[k]['rmse']:.3f}  cost {info['cost']:.3f}  n {np.round(p.n)}", flush=True)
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
            summary("outflow_fixed1984", sr, c["p"], c["cost"], f10, grav, lv)]
    res = pd.DataFrame(rows)
    res["n_on_bound"] = [False, on_bound]
    res["candidate"] = [False, bool(res.loc[1, "c2"] and res.loc[1, "c4"] and not on_bound)]
    pd.DataFrame([{"k": k, "rmse_recharge": v["rmse"], "cal_cost": v["cost"], "n_recharge": v["p"].n[0],
                   "n_urban": v["p"].n[1], "n_river": v["p"].n[2]} for k, v in sorted(cache.items())]).to_csv(
        GENERATED / "avra_outflow_fit3.csv", index=False, float_format="%.4f")
    res.to_csv(GENERATED / "avra_outflow_fit3_scores.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_params_outflow3.json").write_text(json.dumps({
        "frozen": "2026-12-16", "inputs": "tenth revision", "fitted_to_test_years": [K],
        "outflow": "k_recharge_rest * (H_recharge - H84)", "H84_ft": h84,
        "calibration_years": list(B.CAL), "cost": c["cost"], "cost_seventh": info7["cost"],
        "parameters": dict(zip(B.names(), map(float, c["p"].vector())))}, indent=1))
    pd.set_option("display.width", 250)
    print(res.T.to_string())
    print("best k", round(best, 1), "params", dict(zip(B.names(), np.round(c["p"].vector(), 4))))


if __name__ == "__main__":
    main()
