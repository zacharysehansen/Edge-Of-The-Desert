"""The held out test on 2011 to 2024 (ticket 07).

Scoring was fixed in the publication before the test was run (results,
"How the test is run and scored", December 6, 2026). Each criterion function
returns a table and a pass flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from pipeline import budget as B

TEST = (2011, 2024)
CHI2_LEVEL = 0.95
LEVER_STEP = 0.10
RECHARGE_TERMS = ("recharge_facility", "recharge_incidental", "recharge_effluent_reach")


def net_matrix(inputs: pd.DataFrame, years: np.ndarray, scale: dict | None = None) -> np.ndarray:
    """Inputs minus pumping per zone and year; scale maps (zone, kind) to a factor
    for years in TEST, kind 'pumping' or 'recharge'."""
    x = inputs[inputs.zone.isin(B.ZONES)].copy()
    kind = np.where(x.term == "pumping", "pumping",
                    np.where(x.term.isin(RECHARGE_TERMS), "recharge", "other"))
    f = np.ones(len(x))
    for (z, k), v in (scale or {}).items():
        f[(x.zone.values == z) & (kind == k) & (x.year.between(*TEST).values)] = v
    x["v"] = x.af * f * np.where(kind == "pumping", -1.0, 1.0)
    return (x.pivot_table(index="year", columns="zone", values="v", aggfunc="sum")
            .reindex(index=years, columns=B.ZONES).fillna(0.0).values)


def simulate(s, p, inputs, scale=None):
    years = np.arange(B.CAL[0] - 45, TEST[1] + 1)  # 1940 to 2024
    return B.run(s, p, net=net_matrix(inputs, years, scale), years=years)


def _observed(levels):
    lv = levels[~levels.flagged]
    return lv.pivot(index="year", columns="zone", values="median_rise_ft").reindex(columns=B.ZONES)


def criterion_persistence(s, run, levels) -> tuple[pd.DataFrame, bool]:
    obs = _observed(levels)
    sim = pd.DataFrame(B.observed_equivalent(s, run["dH"]), index=run["years"], columns=B.ZONES)
    rows = []
    for z in B.ZONES:
        yrs = [y for y in range(TEST[0], TEST[1] + 1)
               if y in obs.index and y - 1 in obs.index
               and not np.isnan(obs.loc[y, z]) and not np.isnan(obs.loc[y - 1, z])]
        o = obs.loc[yrs, z].values
        q = sim.loc[yrs, z].values
        pers = obs.loc[[y - 1 for y in yrs], z].values
        rows.append({"zone": z, "years": len(yrs), "rmse_budget": np.sqrt(np.mean((o - q) ** 2)),
                     "rmse_persistence": np.sqrt(np.mean((o - pers) ** 2)),
                     "nse": 1 - np.sum((o - q) ** 2) / np.sum((o - o.mean()) ** 2),
                     "r": np.corrcoef(o, q)[0, 1]})
    t = pd.DataFrame(rows)
    t["beats"] = t.rmse_budget < t.rmse_persistence
    judged = t[t.zone.isin(["urban", "recharge"])]
    return t, bool(judged.beats.all())


def criterion_direction(s, run, levels) -> tuple[pd.DataFrame, bool]:
    obs = _observed(levels)
    sim = pd.DataFrame(B.observed_equivalent(s, run["dH"]), index=run["years"], columns=B.ZONES)
    rows = []
    for z in B.ZONES:
        yrs = [y for y in range(TEST[0], TEST[1] + 1) if y in obs.index and not np.isnan(obs.loc[y, z])]
        o, q = obs.loc[yrs, z].sum(), sim.loc[yrs, z].sum()
        rows.append({"zone": z, "observed_total_ft": o, "budget_total_ft": q,
                     "same_sign": bool(np.sign(o) == np.sign(q))})
    t = pd.DataFrame(rows)
    return t, bool(t.same_sign.all())


def storage_ft(s, run, start, end, zone) -> float:
    """Budget storage change in feet of water over model years start+1 to end."""
    i = B.ZONES.index(zone)
    m = (run["years"] > start) & (run["years"] <= end)
    return float(run["dS"][m, i].sum() / s.area_acres[i])


def criterion_gravity(s, run, grav: pd.DataFrame) -> tuple[pd.DataFrame, bool, float, float]:
    g = grav[(grav.network == "tucson")].copy()
    g["budget_ft"] = [storage_ft(s, run, a, b, z) for a, b, z in zip(g.start, g.end, g.zone)]
    g["z"] = (g.budget_ft - g.mean_ft) / g.se_ft
    g["inside_95"] = g.budget_ft.between(g.low95_ft, g.high95_ft)
    stat = float((g.z ** 2).sum())
    cut = float(chi2.ppf(CHI2_LEVEL, len(g)))
    return g, stat <= cut, stat, cut


def gravity_diagnostic(s, run, grav: pd.DataFrame) -> pd.DataFrame:
    g = grav[(grav.network == "river") & (grav.n >= 3)].copy()
    g["budget_ft"] = [storage_ft(s, run, a, b, z) for a, b, z in zip(g.start, g.end, g.zone)]
    g["inside_95"] = g.budget_ft.between(g.low95_ft, g.high95_ft)
    return g


def criterion_levers(s, p, inputs) -> tuple[pd.DataFrame, bool]:
    base = simulate(s, p, inputs)["H"][-1]
    rows = []
    for z in B.ZONES:
        for kind, up_sign in (("pumping", -1), ("recharge", 1)):
            for f in (1 + LEVER_STEP, 1 - LEVER_STEP):
                h = simulate(s, p, inputs, {(z, kind): f})["H"][-1]
                d = h - base
                want = up_sign * (1 if f > 1 else -1)
                own = d[B.ZONES.index(z)]
                others = np.delete(d, B.ZONES.index(z))
                ok = (np.sign(own) == want) and np.all(others * want >= -1e-9)
                rows.append({"zone": z, "lever": kind, "factor": f,
                             **{f"dH2024_{zz}": v for zz, v in zip(B.ZONES, d)}, "correct": bool(ok)})
    t = pd.DataFrame(rows)
    return t, bool(t.correct.all())
