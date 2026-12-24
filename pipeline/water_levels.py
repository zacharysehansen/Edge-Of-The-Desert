"""Measured water levels per zone per year (ticket 01).

Sources: ADWR's Groundwater Site Inventory (GWSI) water level table and USGS
field measurements of depth to water. GWSI site IDs and USGS site numbers are
the same 15 digit IDs for most wells, so a measurement in both is kept once,
from GWSI.

Aggregation rule, fixed before looking at the test years:
1. Drop measurements taken while the well or a nearby well was pumping,
   recently pumped, dry, obstructed, flowing, injecting or otherwise flagged,
   and values that were estimated or reported rather than measured.
2. One value per well per calendar year, the median depth to water.
3. A well contributes a yearly change only when it was measured in two
   consecutive years. Change is positive when the water table rose.
4. A zone's change for a year is the median of its wells' changes. Wells that
   start and stop therefore never create jumps, since a well only ever
   contributes changes measured against itself.
5. Years with fewer than MIN_WELLS contributing wells are flagged, not filled.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MIN_WELLS = 5

# GWSI remark codes (Code_Tables/GWSI_MR_CODES) that make a level unusable
BAD_REMARKS = set("CDEFGHIJKMNOPRSTVWX")
# GWSI measurement method codes for values not measured in the well
BAD_METHODS = {"E", "R"}
USGS_OK_QUALIFIERS = {"Static"}


def load_gwsi(gwsi_dir: Path) -> pd.DataFrame:
    """GWSI's usable levels. Parsed once per process (the workbooks take most of a minute); callers get a copy."""
    return _load_gwsi(Path(gwsi_dir)).copy()


@lru_cache(maxsize=1)
def _load_gwsi(gwsi_dir: Path) -> pd.DataFrame:
    d = Path(gwsi_dir) / "Data_Tables"
    sites = pd.read_excel(d / "GWSI_SITES.xlsx", usecols=[
        "SITE_WELL_SITE_ID", "SITE_LATITUDE_DECIMAL", "SITE_LONGIT_DECIMAL", "SITE_AMA_CODE_ENTRY"])
    lv = pd.read_excel(d / "GWSI_WW_LEVELS.xlsx", usecols=[
        "WLWA_SITE_WELL_SITE_ID", "WLWA_MEASUREMENT_DATE", "WLWA_DEPTH_TO_WATER",
        "WLWA_METHOD_CODE", "WLWA_REMARK_CODE"])
    lv = lv[~lv.WLWA_REMARK_CODE.isin(BAD_REMARKS) & ~lv.WLWA_METHOD_CODE.isin(BAD_METHODS)]
    m = lv.merge(sites, left_on="WLWA_SITE_WELL_SITE_ID", right_on="SITE_WELL_SITE_ID")
    return pd.DataFrame({
        "site": m.SITE_WELL_SITE_ID.astype("int64").astype(str),
        "lon": m.SITE_LONGIT_DECIMAL, "lat": m.SITE_LATITUDE_DECIMAL,
        "date": pd.to_datetime(m.WLWA_MEASUREMENT_DATE).dt.normalize(),
        "dtw_ft": pd.to_numeric(m.WLWA_DEPTH_TO_WATER, errors="coerce"),
        "source": "gwsi",
    }).dropna(subset=["dtw_ft", "lon", "lat", "date"])


def load_usgs(jsonl: Path) -> pd.DataFrame:
    u = pd.read_json(jsonl, lines=True, dtype={"monitoring_location_id": str})
    ok = u.qualifier.apply(lambda q: q is None or set(q) <= USGS_OK_QUALIFIERS)
    u = u[ok]
    return pd.DataFrame({
        "site": u.monitoring_location_id.str.split("-", n=1).str[1],
        "lon": u.lon, "lat": u.lat,
        "date": pd.to_datetime(u.time.str[:10]),
        "dtw_ft": pd.to_numeric(u.value, errors="coerce"),
        "source": "usgs",
    }).dropna(subset=["dtw_ft", "lon", "lat", "date"])


def combine(gwsi: pd.DataFrame, usgs: pd.DataFrame) -> pd.DataFrame:
    """One row per well per date, GWSI preferred."""
    both = pd.concat([gwsi, usgs], ignore_index=True)
    return both.drop_duplicates(subset=["site", "date"], keep="first")


def well_years(levels: pd.DataFrame) -> pd.DataFrame:
    """Median depth to water per well per calendar year."""
    lv = levels.assign(year=levels.date.dt.year)
    return (lv.groupby(["zone", "site", "year"], as_index=False)
              .agg(dtw_ft=("dtw_ft", "median"), n_meas=("dtw_ft", "size")))


def well_changes(wy: pd.DataFrame) -> pd.DataFrame:
    """Rise in feet from the previous year, for wells measured in both years."""
    wy = wy.sort_values(["zone", "site", "year"])
    g = wy.groupby(["zone", "site"])
    wy = wy.assign(rise_ft=-g.dtw_ft.diff(), gap=g.year.diff())
    return wy[wy.gap == 1].drop(columns="gap")


def zone_series(changes: pd.DataFrame, start: int = 1940, end: int | None = None) -> pd.DataFrame:
    """Per zone and year: median rise, spread, wells used, flag, cumulative rise."""
    end = end or int(changes.year.max())
    stats = (changes.groupby(["zone", "year"]).rise_ft
             .agg(median_rise_ft="median", q25_ft=lambda s: s.quantile(0.25),
                  q75_ft=lambda s: s.quantile(0.75), n_wells="size"))
    out = []
    for z in sorted(changes.zone.unique()):
        idx = pd.Index(range(start + 1, end + 1), name="year")
        s = stats.loc[z].reindex(idx) if z in stats.index.get_level_values(0) else pd.DataFrame(index=idx)
        s = s.assign(zone=z)
        s["n_wells"] = s["n_wells"].fillna(0).astype(int)
        s["flagged"] = s.n_wells < MIN_WELLS
        step = s.median_rise_ft.where(~s.flagged)
        s["cumulative_rise_ft"] = step.fillna(0).cumsum()
        out.append(s.reset_index())
    cols = ["zone", "year", "median_rise_ft", "q25_ft", "q75_ft", "n_wells", "flagged",
            "cumulative_rise_ft"]
    return pd.concat(out, ignore_index=True)[cols]


def rise_between(series: pd.DataFrame, zone: str, y0: int, y1: int) -> float:
    """Sum of median yearly rises after y0 up to y1 (flagged years add nothing)."""
    s = series[(series.zone == zone) & (series.year > y0) & (series.year <= y1)]
    return float(s.median_rise_ft.where(~s.flagged).fillna(0).sum())
