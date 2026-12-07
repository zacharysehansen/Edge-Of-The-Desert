"""Climate futures (ticket 09): the rules fixed in the methodology, commit c26c410.

- correct(): each run, zone and season is scaled (precipitation) or shifted
  (temperature) so its 1985 to 2014 mean equals PRISM's.
- rank(): runs ranked by corrected 2050 to 2100 precipitation, winter plus
  summer, averaged over the zones weighted by area; the dry, middle and wet
  futures are positions 3, 13 and 22 of the 24 SSP2 4.5 runs (4, 14 and 24 if all 27 existed), each with
  the two runs on either side.
- drought(): model years 2036 to 2045 take the observed 1947 to 1956
  precipitation as a ratio to the 1895 to 2024 PRISM mean, times the run's
  own 2026 to 2100 mean, per zone and season. Temperatures are unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASELINE = (1985, 2014)
RANK_YEARS = (2050, 2100)
FUTURE_YEARS = (2026, 2100)
DROUGHT_YEARS = (2036, 2045)
PERCENTILES = {"dry": 10, "middle": 50, "wet": 90}
HALF_WIDTH = 2
PPT = ("winter_ppt", "summer_ppt")
TEMP = ("winter_tmax", "summer_tmax", "winter_tmean", "summer_tmean")


def correct(runs: pd.DataFrame, prism: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """runs: run, zone, model_year and the seasonal columns. prism: zone, model_year, same."""
    b = lambda d: d[d.model_year.between(*BASELINE)]  # noqa: E731
    pm = b(prism).groupby("zone")[[*PPT, *TEMP]].mean()
    rm = b(runs).groupby(["run", "zone"])[[*PPT, *TEMP]].mean()
    out = runs.copy()
    rows = []
    for (run, z), r in rm.iterrows():
        m = (out.run == run) & (out.zone == z)
        rec = {"run": run, "zone": z}
        for v in PPT:
            k = pm.loc[z, v] / r[v]
            out.loc[m, v] *= k
            rec[f"{v}_ratio"] = k
        for v in TEMP:
            k = pm.loc[z, v] - r[v]
            out.loc[m, v] += k
            rec[f"{v}_shift"] = k
        rows.append(rec)
    return out, pd.DataFrame(rows)


def position(p: float, n: int) -> int:
    """0 based position of percentile p among n sorted runs (nearest rank on n - 1)."""
    return int(round(p / 100 * (n - 1)))


def rank(runs: pd.DataFrame, area: dict) -> pd.DataFrame:
    x = runs[runs.model_year.between(*RANK_YEARS)]
    p = (x.assign(p=x.winter_ppt + x.summer_ppt).groupby(["run", "zone"]).p.mean().unstack())
    w = pd.Series(area)[p.columns]
    score = (p * w).sum(axis=1) / w.sum()
    r = score.sort_values().rename("ppt_2050_2100").reset_index()
    r["position"] = np.arange(len(r))
    r["future"], r["representative"] = "", False
    for f, pc in PERCENTILES.items():
        i = position(pc, len(r))
        sel = r.position.between(i - HALF_WIDTH, i + HALF_WIDTH)
        r.loc[sel, "future"] = f
        r.loc[r.position == i, "representative"] = True
    return r


def drought(runs: pd.DataFrame, prism: pd.DataFrame, window: tuple[int, int]) -> pd.DataFrame:
    lt = prism.groupby("zone")[list(PPT)].mean()
    obs = prism[prism.model_year.between(*window)].sort_values("model_year")
    years = np.arange(DROUGHT_YEARS[0], DROUGHT_YEARS[1] + 1)
    assert len(years) == window[1] - window[0] + 1
    fut = runs[runs.model_year.between(*FUTURE_YEARS)]
    own = fut.groupby(["run", "zone"])[list(PPT)].mean()
    out = runs.copy()
    for z in out.zone.unique():
        o = obs[obs.zone == z]
        for v in PPT:
            ratio = o[v].values / lt.loc[z, v]
            for y, k in zip(years, ratio):
                m = (out.zone == z) & (out.model_year == y)
                out.loc[m, v] = k * own.loc[list(zip(out.loc[m, "run"], out.loc[m, "zone"])), v].values
    return out
