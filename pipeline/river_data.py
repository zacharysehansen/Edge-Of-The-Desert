"""River inputs (ticket 16): USGS daily flows and the Living River June miles and releases.

The Living River reports (Sonoran Institute) publish June flow extent and the
reach water budgets only as charts. The values below were read from the charts
of the 2025 supplementary report (water years 2013 to 2024), page 12 (northwest
reach, total miles of June flow, the line), page 13 (Heritage reach, June miles,
bars; 2023 is 0.11 and 2024 is 0.14 in the report text), page 9 (northwest
reach, Agua Nueva and Tres Rios releases, upper panel) and page 10 (Heritage
reach, effluent or groundwater input, left panel). Chart reading is good to
about half a mile and 1,000 acre feet (northwest) or 200 acre feet (Heritage).

USGS daily mean discharge for water years 2013 to 2024 is pulled once into
data/raw/v5/usgs_streamflow/dv_wy2013_2024.rdb.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DV = ROOT / "data" / "raw" / "v5" / "usgs_streamflow" / "dv_wy2013_2024.rdb"
DV_URL = ("https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites=09482500,09486500,09486520"
          "&startDT=2012-10-01&endDT=2024-09-30&parameterCd=00060&statCd=00003")
GAGES = {"09482500": "Congress Street", "09486500": "Cortaro", "09486520": "Trico Road"}
REACH_GAGES = {"heritage": ["Congress Street"], "northwest": ["Cortaro", "Trico Road"]}
REACH_MILES = {"heritage": 6.0, "northwest": 23.0}

# Living River 2025, water years. June miles flowing.
NW_JUNE_MILES = {2013: 23.0, 2014: 19.5, 2015: 16.2, 2016: 22.2, 2017: 21.5, 2018: 22.4,
                 2019: 20.4, 2020: 23.0, 2021: 23.0, 2022: 22.0, 2023: 21.9, 2024: 22.2}
HERITAGE_JUNE_MILES = {2020: 2.0, 2021: 1.24, 2022: 0.23, 2023: 0.11, 2024: 0.14}
# Releases, acre feet a year.
AGUA_NUEVA_AF = {2013: 22000, 2014: 11000, 2015: 8000, 2016: 8500, 2017: 6500, 2018: 5500,
                 2019: 9500, 2020: 11500, 2021: 7000, 2022: 6500, 2023: 6500, 2024: 6500}
TRES_RIOS_AF = {2013: 25000, 2014: 35500, 2015: 34000, 2016: 34000, 2017: 33000, 2018: 30000,
                2019: 31500, 2020: 32000, 2021: 32000, 2022: 32500, 2023: 33000, 2024: 31500}
HERITAGE_AF = {2019: 700, 2020: 2000, 2021: 1400, 2022: 1600, 2023: 300, 2024: 300}
# Living River 2024, page 11: the highest monthly rate in the Heritage reach.
W2_GPM = 4000
AF_PER_GPM_YEAR = 525600 / 325851.43


def living_river() -> pd.DataFrame:
    rows = []
    for y in range(2013, 2025):
        rows.append({"reach": "northwest", "year": y, "june_miles": NW_JUNE_MILES[y],
                     "release_af": AGUA_NUEVA_AF[y] + TRES_RIOS_AF[y]})
    for y, m in HERITAGE_JUNE_MILES.items():
        rows.append({"reach": "heritage", "year": y, "june_miles": m, "release_af": HERITAGE_AF[y]})
    return pd.DataFrame(rows)


def daily() -> pd.DataFrame:
    if not DV.exists():
        DV.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(DV_URL, timeout=300)
        r.raise_for_status()
        DV.write_text(r.text)
    rows = [ln.split("\t") for ln in DV.read_text().splitlines() if ln.startswith("USGS\t")]
    d = pd.DataFrame({"site_no": [r[1] for r in rows], "date": pd.to_datetime([r[2] for r in rows]),
                      "cfs": pd.to_numeric([r[3] for r in rows], errors="coerce")})
    d["gage"] = d.site_no.map(GAGES)
    d["water_year"] = d.date.dt.year + (d.date.dt.month >= 10)
    return d[["gage", "date", "water_year", "cfs"]]


def permanence() -> pd.DataFrame:
    """Share of each water year's days with a mean flow above zero, by gage (days with no value left out)."""
    d = daily().dropna(subset=["cfs"])
    g = d.groupby(["gage", "water_year"])
    return pd.DataFrame({"days": g.cfs.size(), "flow_days": g.cfs.apply(lambda x: int((x > 0).sum()))}
                        ).assign(share=lambda t: t.flow_days / t.days).reset_index()


if __name__ == "__main__":
    print(living_river().to_string())
    print(permanence().pivot(index="water_year", columns="gage", values="share").round(3).to_string())
