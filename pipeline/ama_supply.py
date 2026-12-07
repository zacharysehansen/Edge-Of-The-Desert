"""Pumping per zone 2011 to 2024 from ADWR's AMA supply and demand data (ticket 03).

Source: the data behind ADWR's AMA Annual Supply and Demand dashboard, exported
from ADWR's Query Center (fetch.ama_supply_demand). It gives Tucson AMA totals
by sector and water type for 1985 onward, but not well locations.

Which rows are pumping. Checked against the ADWR model for 1985 to 2010
(ticket 02), see splice():
- municipal: municipal Groundwater plus Remediation water. The rows under
  "AWS Groundwater Accounting" (Groundwater Allowance Pumping, Excess) label
  part of the same water for assured supply accounting and are not added.
- municipal_recovery: Recovered CAP and Recovered Effluent, municipal and
  industrial. These are wells pumping water stored at recharge facilities.
- agriculture: agricultural and Indian Groundwater.
- mining and industrial_other: industrial Groundwater plus Poor Quality GW,
  split by the mining share of industrial demand in the same year.

Zone split. With no well locations, each sector's AMA total is split by the
zone shares of that sector's pumping in the ADWR model over SHARE_YEARS. This
holds where pumping stays in the same well fields, and is the main assumption
of the series. Pumping outside the three zones keeps its share as zone ''.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SHARE_YEARS = (2006, 2010)
SECTORS = ("municipal", "municipal_recovery", "agriculture", "mining", "industrial_other")


def load_tucson(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv, encoding="utf-8-sig")
    d = d[d.AMA.str.upper().str.startswith("TUCSON")]
    return d.rename(columns={"YEAR": "year", "SECTOR": "sector", "CATEGORY": "category",
                             "PARENT WATER TYPE OR SECTOR": "parent",
                             "BUDGET ELEMENT": "element", "QUANTITY": "af"})


def _rows(d: pd.DataFrame, sector: str, category: str, parent: str, element: str) -> pd.Series:
    m = (d.sector == sector) & (d.category == category) & (d.parent == parent) & (d.element == element)
    return d[m].groupby("year").af.sum()


def sector_pumping(d: pd.DataFrame) -> pd.DataFrame:
    """Tucson AMA pumping by model sector, acre feet, one row per year."""
    years = pd.Index(sorted(d.year.unique()), name="year")

    def get(*key):
        return _rows(d, *key).reindex(years, fill_value=0.0)

    ind_gw = (get("Industrial", "Supply", "Groundwater", "Groundwater")
              + get("Industrial", "Supply", "Groundwater", "Poor Quality GW"))
    ind_dem = d[(d.sector == "Industrial") & (d.category == "Demand")].groupby("year").af.sum()
    mine_dem = d[(d.sector == "Industrial") & (d.category == "Demand")
                 & (d.element == "Mining Facilities")].groupby("year").af.sum()
    mine_share = (mine_dem / ind_dem).reindex(years).fillna(0.0)
    out = pd.DataFrame({
        "municipal": get("Municipal", "Supply", "Groundwater", "Groundwater")
        + get("Municipal", "Supply", "Groundwater", "Remediation water"),
        "municipal_recovery": sum(get(s, "Supply", p, e) for s in ("Municipal", "Industrial")
                                  for p, e in (("CAP", "Recovered CAP"),
                                               ("Effluent", "Recovered Effluent"))),
        "agriculture": get("Agricultural", "Supply", "Groundwater", "Groundwater")
        + get("Indian", "Supply", "Groundwater", "Groundwater"),
        "mining": ind_gw * mine_share,
        "industrial_other": ind_gw * (1 - mine_share),
    }, index=years)
    return out


def model_sector_pumping(stresses: pd.DataFrame) -> pd.DataFrame:
    """Ticket 02 pumping summed over the whole model, by sector."""
    p = stresses[stresses.term.str.startswith("pumping_")]
    return (p.assign(sector=p.term.str.removeprefix("pumping_"))
             .pivot_table(index="year", columns="sector", values="af", aggfunc="sum")
             .reindex(columns=list(SECTORS), fill_value=0.0))


def splice(ama: pd.DataFrame, model: pd.DataFrame, years=(1985, 2010)) -> pd.DataFrame:
    """Per sector: ADWR totals over model totals in the overlap years."""
    a = ama.loc[years[0]:years[1]]
    m = model.loc[years[0]:years[1]]
    rows = []
    for s in SECTORS:
        ok = m[s] > 1000
        r = (a[s][ok] / m[s][ok])
        rows.append({"sector": s, "ratio_median": r.median(), "ratio_min": r.min(),
                     "ratio_max": r.max(), "ratio_2006_2010": a[s].loc[2006:2010].sum()
                     / max(m[s].loc[2006:2010].sum(), 1e-9)})
    return pd.DataFrame(rows)


def zone_shares(stresses: pd.DataFrame, years=SHARE_YEARS) -> pd.DataFrame:
    """Share of each sector's model pumping in each zone ('' = outside zones)."""
    p = stresses[stresses.term.str.startswith("pumping_") & stresses.year.between(*years)]
    p = p.assign(sector=p.term.str.removeprefix("pumping_"))
    t = p.groupby(["sector", "zone"]).af.sum()
    return (t / t.groupby(level=0).transform("sum")).rename("share").reset_index()


def zone_pumping(ama: pd.DataFrame, shares: pd.DataFrame, years=(2011, 2024)) -> pd.DataFrame:
    """Long table year, zone, term, af for the given years."""
    a = ama.loc[years[0]:years[1]]
    rows = []
    for _, r in shares.iterrows():
        for y, v in a[r.sector].items():
            rows.append({"year": int(y), "zone": r.zone, "term": f"pumping_{r.sector}",
                         "af": v * r.share})
    return pd.DataFrame(rows)
