"""Groundwater storage change from repeat gravity surveys (ticket 05).

USGS measures gravity at the same stations every one to three years. A change
in gravity of 12.77 microGal equals a change of one foot of water stored
beneath the station (infinite slab approximation, Pool and Anderson 2008), so
storage change comes out as feet of water, which is specific yield times water
level change and needs no area.

Sources
- Tucson Basin and Avra Valley network, 2016 to 2019 (USGS data release,
  DOI 10.5066/P93513GH): change per station in feet of water with its
  standard deviation, as published.
- Same network, 2021 (ScienceBase 60c7aadbd34e86b9389b2436): gravity per
  station plus the gravity change caused by land surface movement measured by
  InSAR (satellite radar) from April 2019 to April 2021, which is removed.
- Santa Cruz River (Heritage project) network, 2019 to 2024 (ScienceBase
  62a3804bd34ec53d2770bd9b): spring surveys 2020 to 2024 near the river
  downtown, used year to year.
- Carruth and others (2018), Table 1: storage change in the monitored parts
  of Avra Valley and the Tucson Basin for five intervals from 2003 to 2016, in
  acre feet. Those parts do not match our zones and the report has no station
  table, so these stay basin totals.

Zone summary per interval: mean of station changes, with the standard error
across stations (spread over the square root of the count), which includes
measurement noise and the spatial sampling error. Stations outside the zones
are kept and listed with zone ''.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import zones

UGAL_PER_FT = 12.77
MISSING = -999


def _stations(df, lat="Latitude", lon="Longitude"):
    return df.rename(columns={"Station": "station", lat: "lat", lon: "lon"})


def tucson_2016_2019(csv: Path) -> pd.DataFrame:
    d = _stations(pd.read_csv(csv))
    rows = []
    for a, b in (("2016", "2018"), ("2018", "2019")):
        rows.append(pd.DataFrame({
            "station": d.station, "lon": d.lon, "lat": d.lat, "network": "tucson",
            "start": int(a), "end": int(b),
            "dh2o_ft": d[f"dH2O_{a}_to_{b}_ft"], "sd_ft": d[f"dH2O_sd_{a}_to_{b}_ft"]}))
    return pd.concat(rows, ignore_index=True)


def tucson_2019_2021(csv_2016_2019: Path, csv_2021: Path) -> pd.DataFrame:
    a = _stations(pd.read_csv(csv_2016_2019))[["station", "lon", "lat", "g_2019", "g_sd_2019"]]
    b = _stations(pd.read_csv(csv_2021, na_values=["No Data"]))
    m = a.merge(b[["station", "g_2021", "sd_2021",
                   "g_change_from_LSE_change_by_InSAR_2019-04_to_2021-04"]], on="station")
    # stations without an InSAR correction are left out rather than assumed still
    m = m.dropna(subset=["g_change_from_LSE_change_by_InSAR_2019-04_to_2021-04"])
    corr = m["g_change_from_LSE_change_by_InSAR_2019-04_to_2021-04"]
    dg = m.g_2021 - m.g_2019 - corr
    return pd.DataFrame({
        "station": m.station, "lon": m.lon, "lat": m.lat, "network": "tucson",
        "start": 2019, "end": 2021, "dh2o_ft": dg / UGAL_PER_FT,
        "sd_ft": np.hypot(m.g_sd_2019, m.sd_2021) / UGAL_PER_FT})


def river_network(csv: Path) -> pd.DataFrame:
    """Year to year change between the spring (March) surveys of the river network."""
    d = _stations(pd.read_csv(csv))
    surveys = sorted({c[:-2] for c in d.columns if c.endswith("_g")})
    spring = [s for s in surveys if s[5:7] == "03"]
    rows = []
    for s0, s1 in zip(spring, spring[1:]):
        g0, g1 = d[f"{s0}_g"], d[f"{s1}_g"]
        sd0, sd1 = d[f"{s0}_sd"], d[f"{s1}_sd"]
        # values stored rounded to a few digits (for example 9.79E+08) are unusable
        ok = (g0 != MISSING) & (g1 != MISSING) & (g0 % 1e5 != 0) & (g1 % 1e5 != 0)
        rows.append(pd.DataFrame({
            "station": d.station[ok], "lon": d.lon[ok], "lat": d.lat[ok], "network": "river",
            "start": int(s0[:4]), "end": int(s1[:4]),
            "dh2o_ft": (g1 - g0)[ok] / UGAL_PER_FT,
            "sd_ft": np.hypot(sd0, sd1)[ok] / UGAL_PER_FT}))
    return pd.concat(rows, ignore_index=True)


def assign_zones(st: pd.DataFrame, zs: dict | None = None) -> pd.DataFrame:
    return st.assign(zone=zones.assign(st.lon.values, st.lat.values, zs or zones.load()))


def zone_summary(st: pd.DataFrame) -> pd.DataFrame:
    g = st[st.zone != ""].groupby(["network", "start", "end", "zone"]).dh2o_ft
    out = g.agg(n="count", mean_ft="mean", sd_between_ft="std").reset_index()
    out["se_ft"] = out.sd_between_ft / np.sqrt(out.n)
    out["low95_ft"] = out.mean_ft - 1.96 * out.se_ft
    out["high95_ft"] = out.mean_ft + 1.96 * out.se_ft
    return out


def report_table1(sir2018_txt: Path) -> pd.DataFrame:
    """Gravity derived storage change (acre feet) from Carruth and others (2018), Table 1."""
    intervals = [(2003, 2006), (2006, 2008), (2008, 2011), (2011, 2014), (2014, 2016)]
    rows = []
    for line in Path(sir2018_txt).read_text().splitlines():
        m = re.match(r"\s*∆S in monitored area of (Avra|Tucson)\s+(.*)$", line)
        if m:
            vals = re.findall(r"unknown|net 0|[–-]?[\d,]+", m.group(2))
            basin = "Avra Valley" if m.group(1) == "Avra" else "Tucson Basin"
            for (a, b), v in zip(intervals, vals):
                af = (np.nan if v == "unknown" else 0.0 if v == "net 0"
                      else float(v.replace(",", "").replace("–", "-")))
                rows.append({"basin": basin, "start": a, "end": b, "storage_change_af": af})
    return pd.DataFrame(rows)
