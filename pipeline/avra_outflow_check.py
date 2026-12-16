"""Avra Valley overshoot: a bound check on unplaced recovery and an outflow fitted to gravity.

Run with  python -m pipeline.avra_outflow_check . Built after the test,
December 16, 2026 (ticket 23). Results go to the ticket, not the publication.

RULE, fixed before the run (2026-12-16).

Why. The tenth revision rises 27.9 ft in the recharge zone over 2011 to 2024
against 10.0 measured, nearly all of it a steady overshoot of about 1.3 ft a
year. Calibration on 1985 to 2010 set all three links out of the recharge zone
(to the urban zone, the river zone and the rest of the basin) to zero, so the
zone keeps every acre foot recharged there. Recharge grew mostly after 2010,
so the calibration years cannot set how fast it leaves. Well level pumping
records are not expected (user, 2026-12-16).

(1) Bound check. On the tenth revision's inputs, in each test year the
recovery that ADWR's Clearwater records do not place, other holders' same year
recovery and Tucson Water's long term credits recovered, is moved from the urban
and river zones (in their ratio that year) into the recharge zone. This is the
most those records could explain. Scored with the seventh revision's
parameters. Nothing is adopted from it.

(2) Outflow fit. The link from the recharge zone to the rest of the basin,
k_recharge_rest, is held at each value of a grid of 31 from 0 to its stability
limit, and the other eleven parameters are refitted on 1985 to 2010 at each
value. On the tenth revision's inputs, the value kept is the one with the
smallest sum of squared z over the Tucson network's three recharge zone gravity
intervals (2016 to 2018, 2018 to 2019, 2019 to 2021). Gravity measures stored
water directly and is no longer a pass or fail criterion, but it covers test
years, so the result is built after the test and labeled so. The outflow budget
replaces the tenth revision as the stand in if its calibration cost is no more
than 10 percent above the seventh revision's and criteria two and four pass.
Criterion one is reported in all three zones (the river zone counted after the
test, user 2026-12-16), with the gravity sum over the nine intervals for
reference.

Writes publication/generated/avra_outflow_grid.csv and avra_outflow_scores.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import budget as B, revision8_report as r8, revision10_report as r10  # noqa: E402
from pipeline import validation as V, validation_report as vr  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402

K = "k_recharge_rest"


def bound_inputs(f10: pd.DataFrame, cw: pd.DataFrame) -> pd.DataFrame:
    out = f10.copy()
    for y in range(V.TEST[0], V.TEST[1] + 1):
        move = (cw.loc[y, "annual_recovery"] - cw.loc[y, "tw_annual_recovery"]) + cw.loc[y, "tw_lts_recovery"]
        pmp = (out.year == y) & (out.term == "pumping")
        ur = {z: out.loc[pmp & (out.zone == z), "af"].sum() for z in ("urban", "river")}
        # the moved water must not exceed urban and river pumping
        assert move <= sum(ur.values()), y
        out.loc[pmp & (out.zone == "recharge"), "af"] += move
        for z in ur:
            out.loc[pmp & (out.zone == z), "af"] -= move * ur[z] / sum(ur.values())
    return out


def recharge_gravity(s, run, grav) -> float:
    g = grav[(grav.network == "tucson") & (grav.zone == "recharge")]
    z = [(V.storage_ft(s, run, a, b, "recharge") - m) / se for a, b, m, se in zip(g.start, g.end, g.mean_ft, g.se_ft)]
    return float(np.sum(np.square(z)))


def summary(tag, s, p, cost, inputs, grav, lv):
    run, res = vr.score(dict(s=s, p=p, levels=lv), inputs, grav, levels=lv)
    c1, c2 = res["c1"].set_index("zone"), res["c2"].set_index("zone")
    row = {"variant": tag, "k_recharge_rest": p.k[B.LINKS.index(("recharge", ""))], "cal_cost": cost,
           "grav_recharge": recharge_gravity(s, run, grav), "grav_all9": res["stat"], "c2": res["ok2"],
           "c4": res["ok4"]}
    for z in B.ZONES:
        row[f"rmse_{z}"] = c1.loc[z, "rmse_budget"]
        row[f"persist_{z}"] = c1.loc[z, "rmse_persistence"]
        row[f"sim_{z}"] = c2.loc[z, "budget_total_ft"]
        row[f"obs_{z}"] = c2.loc[z, "observed_total_ft"]
    row["c1_two_zones"] = all(row[f"rmse_{z}"] < row[f"persist_{z}"] for z in ("recharge", "urban"))
    row["c1_three_zones"] = row["c1_two_zones"] and row["rmse_river"] < row["persist_river"]
    return row


def main():
    x, lv = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv, sy0)
    cw = r10.clearwater()
    f10, _ = r10.corrected(full, cw)
    fb = bound_inputs(f10, cw)

    rows = [summary("tenth", s, p7, info7["cost"], f10, grav, lv),
            summary("bound", s, p7, info7["cost"], fb, grav, lv)]

    kmax = B.k_max(s)[B.LINKS.index(("recharge", ""))]
    grid = []
    for k in np.linspace(0.0, kmax, 31):
        p, info = B.calibrate(s, lv, sy0, hold={K: float(k)})
        run = V.simulate(s, p, f10)
        grid.append({"k": k, "cal_cost": info["cost"], "grav_recharge": recharge_gravity(s, run, grav),
                     "sy_recharge": p.sy[0], "n_recharge": p.n[0],
                     "test_total_recharge": V.criterion_direction(s, run, lv)[0].set_index("zone")
                     .loc["recharge", "budget_total_ft"]})
        print(f"k {k:8.0f}  cost {info['cost']:.3f}  grav {grid[-1]['grav_recharge']:.2f}  "
              f"rise {grid[-1]['test_total_recharge']:+.1f}", flush=True)
    grid = pd.DataFrame(grid)
    best = float(grid.loc[grid.grav_recharge.idxmin(), "k"])
    pb, infob = B.calibrate(s, lv, sy0, hold={K: best})
    out = summary("outflow", s, pb, infob["cost"], f10, grav, lv)
    out["adopted"] = bool(infob["cost"] <= 1.10 * info7["cost"] and out["c2"] and out["c4"])
    rows.append(out)
    res = pd.DataFrame(rows)
    grid.to_csv(GENERATED / "avra_outflow_grid.csv", index=False, float_format="%.4f")
    res.to_csv(GENERATED / "avra_outflow_scores.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(res.T.to_string())
    print("outflow params:", dict(zip(B.names(), np.round(pb.vector(), 4))))


if __name__ == "__main__":
    main()
