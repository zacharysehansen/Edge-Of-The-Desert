"""Avra Valley outflow fitted to the test years, frozen for the 2025 check.

Run with  python -m pipeline.avra_outflow_fit . Built after the test,
December 16, 2026 (ticket 23). Results go to the ticket, not the publication.

RULE, fixed before the run (2026-12-16).

Why. The tenth revision keeps every acre foot recharged in Avra Valley because
calibration on 1985 to 2010 sets all links out of the recharge zone to zero,
and gravity over 2016 to 2021 interval by interval does not support an outflow
(avra_outflow_check.py). The user decided on December 16, 2026 to set the
outflow from the 2011 to 2024 water levels, which spends the held out test in
the recharge zone.

Fit. k_recharge_rest, the flow from the recharge zone to the rest of the basin
per foot of the zone's level above 1940, is the one parameter set from the test
years. For each trial value the other eleven parameters are refitted on 1985 to
2010 as before, and the budget is run on the tenth revision's inputs. The value
kept minimizes the recharge zone's root mean square error of yearly change over
2011 to 2024, the measure of criterion one, searched on a grid of 61 values
from 0 to 6,000 acre feet a year per foot and refined by a bounded scalar search
around the best grid value, within the stability limit.

Reported. All three zones' criterion one (the river zone counted, user
2026-12-16), with the recharge zone marked as fitted and no longer a test;
criteria two and four; the gravity sum over the nine Tucson intervals and over
the three recharge zone intervals, for reference; the calibration cost against
the seventh revision's. The fit becomes the candidate stand in if criteria two
and four pass. Its parameters are written to budget_params_outflow.json and
frozen: the 2025 check, when ADWR publishes 2025 water levels, scores this file
unchanged. The engine is not moved to it in this step.

Writes publication/generated/avra_outflow_fit.csv, avra_outflow_fit_scores.csv
and budget_params_outflow.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from pipeline import budget as B, revision8_report as r8, revision10_report as r10  # noqa: E402
from pipeline import validation as V  # noqa: E402
from pipeline.avra_outflow_check import K, summary  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402


def main():
    x, lv = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv, sy0)
    f10, _ = r10.corrected(full, r10.clearwater())
    kmax = B.k_max(s)[B.LINKS.index(("recharge", ""))]

    cache = {}

    def rmse(k):
        k = float(k)
        if k not in cache:
            p, info = B.calibrate(s, lv, sy0, hold={K: k})
            run = V.simulate(s, p, f10)
            c1 = V.criterion_persistence(s, run, lv)[0].set_index("zone")
            cache[k] = (c1.loc["recharge", "rmse_budget"], info["cost"], p)
        return cache[k][0]

    grid = np.linspace(0.0, min(6000.0, kmax), 61)
    vals = [rmse(k) for k in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best = float(minimize_scalar(rmse, bounds=(lo, hi), method="bounded", options={"xatol": 1.0}).x)
    if rmse(best) > vals[i]:
        best = float(grid[i])
    _, cost, p = cache[best]

    rows = [summary("tenth", s, p7, info7["cost"], f10, grav, lv), summary("outflow_fit", s, p, cost, f10, grav, lv)]
    res = pd.DataFrame(rows)
    res["candidate"] = [False, bool(res.loc[1, "c2"] and res.loc[1, "c4"])]
    pd.DataFrame([{"k": k, "rmse_recharge": v[0], "cal_cost": v[1]} for k, v in sorted(cache.items())]).to_csv(
        GENERATED / "avra_outflow_fit.csv", index=False, float_format="%.4f")
    res.to_csv(GENERATED / "avra_outflow_fit_scores.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_params_outflow.json").write_text(json.dumps({
        "frozen": "2026-12-16", "inputs": "tenth revision", "fitted_to_test_years": [K],
        "calibration_years": list(B.CAL), "cost": cost, "cost_seventh": info7["cost"],
        "parameters": dict(zip(B.names(), map(float, p.vector())))}, indent=1))
    pd.set_option("display.width", 250)
    print(res.T.to_string())
    print("best k", round(best, 1), "params", dict(zip(B.names(), np.round(p.vector(), 4))))


if __name__ == "__main__":
    main()
