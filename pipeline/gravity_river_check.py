"""Criterion three with the river network added, and the basin direction check.

Run with  python -m pipeline.gravity_river_check  (after revision10_report and
adwr_revision10_report). Added after the test, December 16, 2026 (publication
results, "The gravity criterion with the river network"). Nothing is adopted.

RULE, fixed before the run (2026-12-16).

Why. Criterion three uses the Tucson network's nine zone intervals of 2016 to
2021. One of them, the river zone over 2019 to 2021, rests on 4 stations whose
close agreement gives it a small uncertainty, and it carries most of both
models' gravity sums. USGS's river network along the Santa Cruz has 52 to 56
stations in the river zone in each spring to spring interval of 2020 to 2024.
The rule fixed before the test made that network a diagnostic only.

Scored, for the tenth budget revision and for ADWR's model with the Clearwater
records (its sector run, adwr_revision10_report):
(a) as fixed: the Tucson network's nine intervals;
(b) the nine plus the river network's river zone intervals with at least 3
    stations (four intervals; the river network's urban rows have 1 or 2);
(c) as (b) without the Tucson network's 4 station river interval;
(d) the river network's four intervals alone.
Each is the sum of squared z (model less measured, over the standard error
across stations) against the 95th percentile of chi square with as many
degrees of freedom as intervals, the statistic of criterion three.

Basin direction (planned 2026-12-06 in ticket 05, not computed until now):
USGS's storage change totals in SIR 2018-5154 Table 1 for the Tucson Basin
(2011 to 2014, 2014 to 2016) against the urban plus river zones, and for Avra
Valley (2014 to 2016; 2011 to 2014 is not given) against the recharge zone.
The monitored areas differ from the zones and the report calls the Avra totals
underestimates, so only the sign is judged; acre feet are shown for context.

Writes publication/generated/gravity_river_check.csv, gravity_basin_check.csv
and gravity_river_numbers.tex.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from pipeline import adwr_model as am, adwr_model_report as amr, adwr_run as R  # noqa: E402
from pipeline import adwr_revision10_report as a10, adwr_revision4_report as a4  # noqa: E402
from pipeline import budget as B, revision8_report as r8, revision10_report as r10  # noqa: E402
from pipeline import validation as V, validation_report as vr  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402

SETS = {"fixed": "the Tucson network as fixed", "plus_river": "plus the river network",
        "plus_river_no4": "plus the river network, without the 4 station interval",
        "river_only": "the river network alone"}


def intervals() -> pd.DataFrame:
    g = pd.read_csv(GENERATED / "gravity_zone_intervals.csv")
    g["set_fixed"] = g.network == "tucson"
    riv = (g.network == "river") & (g.zone == "river") & (g.n >= 3)
    four = (g.network == "tucson") & (g.n < 5)
    g["set_plus_river"] = g.set_fixed | riv
    g["set_plus_river_no4"] = g.set_plus_river & ~four
    g["set_river_only"] = riv
    return g


def budget_run():
    x, lv7 = r8.levels7()
    b, full = x["b"], x["inputs"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p, _ = B.calibrate(s, lv7, sy0)
    f10, _ = r10.corrected(full, r10.clearwater())
    return s, V.simulate(s, p, f10)


def adwr_heads():
    src, m, zone, _, _, _ = a4.setup()
    with tempfile.TemporaryDirectory() as tmp:
        _, _, h, _ = a10._one((src, None, "sector", Path(tmp)))
    return m, zone, h


def main():
    g = intervals()
    s, run = budget_run()
    g["budget_ft"] = [V.storage_ft(s, run, a, b, z) for a, b, z in zip(g.start, g.end, g.zone)]
    m, zone, h = adwr_heads()
    g["adwr_ft"] = amr.gravity(h, m, zone, g).model_ft.values
    rows = []
    for key in SETS:
        t = g[g[f"set_{key}"]]
        cut = float(chi2.ppf(V.CHI2_LEVEL, len(t)))
        for model in ("budget", "adwr"):
            zz = (t[f"{model}_ft"] - t.mean_ft) / t.se_ft
            inside = t[f"{model}_ft"].between(t.low95_ft, t.high95_ft)
            rows.append({"set": key, "model": model, "intervals": len(t), "stat": float((zz ** 2).sum()),
                         "cut": cut, "passes": float((zz ** 2).sum()) <= cut, "inside": int(inside.sum())})
    res = pd.DataFrame(rows)

    # basin direction
    basins = pd.read_csv(GENERATED / "gravity_report_basins.csv").dropna()
    basins = basins[basins.start >= 2011]
    ib, top, botm = m.bas6.ibound.array, m.dis.top.array, m.dis.botm.array
    sy, ss = m.upw.sy.array, m.upw.ss.array
    active = (ib > 0).any(axis=0)
    cell_ac = am.CELL_FT ** 2 / 43560.0
    bz = {"Tucson Basin": ("urban", "river"), "Avra Valley": ("recharge",)}
    brows = []
    for r in basins.itertuples():
        zs = bz[r.basin]
        bud = sum(V.storage_ft(s, run, r.start, r.end, z) * s.area_acres[B.ZONES.index(z)] for z in zs)
        adw = sum(R.storage_ft(h[r.start], h[r.end], zone == z, ib, top, botm, sy, ss)
                  * cell_ac * ((zone == z) & active).sum() for z in zs)
        brows.append({"basin": r.basin, "start": r.start, "end": r.end, "usgs_af": r.storage_change_af,
                      "budget_af": bud, "adwr_af": adw,
                      "budget_same_sign": np.sign(bud) == np.sign(r.storage_change_af),
                      "adwr_same_sign": np.sign(adw) == np.sign(r.storage_change_af)})
    bas = pd.DataFrame(brows)

    g.to_csv(GENERATED / "gravity_river_check.csv", index=False, float_format="%.3f")
    bas.to_csv(GENERATED / "gravity_basin_check.csv", index=False, float_format="%.0f")

    def mac(n, v):
        return f"\\newcommand{{\\GrvChk{n}}}{{{v}}}\n"

    tag = {"fixed": "Fixed", "plus_river": "PlusRiver", "plus_river_no4": "NoFour", "river_only": "RiverOnly"}
    o = "% Written by pipeline/gravity_river_check.py. Do not edit.\n"
    for r in res.itertuples():
        k = tag[r.set] + ("Budget" if r.model == "budget" else "Adwr")
        o += mac(f"{k}Stat", f"{r.stat:.1f}") + mac(f"{k}Inside", r.inside)
        o += mac(f"{k}Result", "passes" if r.passes else "fails")
    for k in SETS:
        t = res[res.set == k].iloc[0]
        o += mac(f"{tag[k]}Cut", f"{t.cut:.1f}") + mac(f"{tag[k]}N", t.intervals)
    rv = g[g.set_river_only]
    o += mac("RiverStationsMin", int(rv.n.min())) + mac("RiverStationsMax", int(rv.n.max()))
    o += mac("BasinBudgetSame", int(bas.budget_same_sign.sum())) + mac("BasinAdwrSame", int(bas.adwr_same_sign.sum()))
    o += mac("BasinCount", len(bas))
    for r in bas.itertuples():
        k = ("Tucson" if r.basin.startswith("Tucson") else "Avra") + {2011: "Early", 2014: "Late"}[r.start]
        o += mac(f"{k}Usgs", f"{r.usgs_af:+,.0f}") + mac(f"{k}Budget", f"{r.budget_af:+,.0f}")
        o += mac(f"{k}Adwr", f"{r.adwr_af:+,.0f}")
    (GENERATED / "gravity_river_numbers.tex").write_text(o)

    pd.set_option("display.width", 220)
    cols = ["network", "start", "end", "zone", "n", "mean_ft", "se_ft", "budget_ft", "adwr_ft"]
    print(g[g.set_plus_river][cols].round(2).to_string())
    print(res.round(2).to_string())
    print(bas.to_string())


if __name__ == "__main__":
    main()
