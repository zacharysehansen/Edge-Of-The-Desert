"""Download and read the inputs of the demand model (ticket 12).

Rules are in the methodology ("Demand, fixed before fitting"). Everything
downloaded goes to ``data/raw/v5/demand/`` and is not committed. Values that
utilities publish only in charts or images are transcribed below, each with
its source, because no machine readable copy was found.

    python -m pipeline.demand_data      # download what is missing
"""

from __future__ import annotations

import json
import re
import subprocess

import numpy as np
import pandas as pd
import requests

from pipeline import climate
from pipeline.fetch import SB_FILE, _get
from pipeline.paths import RAW

DIR = RAW / "demand"

# The six cities, the county that holds each (USGS county records, state and
# county FIPS), and the NOAA daily station at each city's airport, or at New
# Mexico State University for Las Cruces (GHCN station list).
CITIES = {
    "Tucson": {"state": "AZ", "county": 19, "station": "USW00023160"},
    "Phoenix": {"state": "AZ", "county": 13, "station": "USW00023183"},
    "Las Vegas": {"state": "NV", "county": 3, "station": "USW00023169"},
    "Albuquerque": {"state": "NM", "county": 1, "station": "USW00023050"},
    "El Paso": {"state": "TX", "county": 141, "station": "USW00023044"},
    "Las Cruces": {"state": "NM", "county": 13, "station": "USC00298535"},
}
AMA = {"Tucson": "TUCSON AMA", "Phoenix": "PHOENIX AMA"}

USGS_PS = SB_FILE + "607607ffd34e018b3201cb92?f=__disk__bd%2Ff6%2F58%2Fbdf658010e1cfa419ec357b7c5446a1d38f84f3d"
EP_ACFR = "https://www.epwater.org/ep-water/uploads/Financial/10acfr-final-website.pdf"
CENSUS_V2024 = ("https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/"
                "counties/totals/co-est2024-alldata.csv")
ACS_B25033 = ("https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/"
              "data/5YRData/acsdt5y2023-b25033.dat")
# Consumer price index, all urban consumers, not seasonally adjusted (BLS series CUUR0000SA0)
CPI = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
OEO_CSV = RAW.parent.parent / "processed" / "projections" / "pima_population_oeo.csv"

# Albuquerque Bernalillo County Water Utility Authority, 2037 Water Conservation
# Plan, Figure 1 (page 7), historical values printed on the chart, 1994 to 2017.
# Total production divided by population served, the State Engineer's method.
ABQ_URL = "https://www.abcwua.org/wp-content/uploads/Conservation_Rebates/2037_Water_Conservation_Plan.pdf"
ABQ_GPCD = dict(zip(range(1994, 2018), [252, 251, 239, 216, 220, 210, 216, 205, 197, 192, 177, 172,
                                         165, 167, 161, 159, 157, 150, 148, 136, 134, 127, 129, 128]))

# Circle of Blue's yearly survey, average monthly water bill (no sewer) for a
# family of four using 100 gallons per person per day, rates as of April 1.
# 2010, 2011 and 2012 from the survey tables (allstats590.jpg for 2010 and 2011,
# 2012WaterPricing590px.jpg), 2014 from WaterPricing2014TableFinal-1.jpg, and
# 2013 as the 2014 bill divided by one plus the table's change from 2013.
# Later surveys publish water alone only in an interactive dashboard.
COB_BILL_100 = {
    "Tucson": {2010: 33.04, 2011: 36.32, 2012: 39.50, 2013: 51.65 / 1.112, 2014: 51.65},
    "Phoenix": {2010: 34.29, 2011: 36.59, 2012: 36.59, 2013: 38.75 / 1.000, 2014: 38.75},
    "Las Vegas": {2010: 32.93, 2011: 36.13, 2012: 41.13, 2013: 42.27 / 1.028, 2014: 42.27},
}

# Tucson Water, "Water Use by Sector in Tucson Water's Service Area" (2008,
# hosted by the UA Water Resources Research Center), gallons per person per
# month in new homes: single family 3,000 (older homes 3,500), multifamily
# 2,400 (older 3,000). No published value for large lots was found, so the
# large lot class is merged with the suburban class, as the rule provides.
TW_SECTOR_URL = "https://wrrc.arizona.edu/sites/default/files/tw_water%20use%20by%20sector.pdf"
CLASS_GAL_PER_MONTH = {"suburb": 3000.0, "core": 2400.0}

# Residential End Uses of Water, Version 2: indoor use in homes retrofitted with
# efficient fixtures and appliances, gallons per person per day.
INDOOR_FLOOR_GPCD = 37.0
AF_PER_GPCD_PERSON = 365.25 / 325851.43   # acre feet a year for one gallon a day


def _download(url: str, name: str, binary: bool = True):
    DIR.mkdir(parents=True, exist_ok=True)
    p = DIR / name
    if not p.exists():
        r = _get(url)
        p.write_bytes(r.content) if binary else p.write_text(r.text)
    return p


def ghcn(station: str):
    """Daily maximum and minimum temperature (F) and rain (inches) at a station, 1980 to 2024."""
    p = DIR / f"ghcn_{station}.csv"
    if not p.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        r = _get(climate.NCEI_URL, params={
            "dataset": "daily-summaries", "stations": station, "dataTypes": "PRCP,TMAX,TMIN",
            "startDate": "1980-01-01", "endDate": "2024-12-31", "units": "standard", "format": "csv"})
        p.write_text(r.text)
    return p


def fetch() -> None:
    for c in CITIES.values():
        ghcn(c["station"])
    _download(USGS_PS, "usgs_public_supply_1985_2015.txt")
    _download(EP_ACFR, "epwater_acfr_fy2026.pdf")
    _download(ABQ_URL, "abcwua_2037_conservation_plan.pdf")
    _download(CENSUS_V2024, "co-est2024-alldata.csv")
    _download(ACS_B25033, "acsdt5y2023-b25033.dat")
    cpi()


def summer_weather(station: str, min_days: int = 166) -> pd.DataFrame:
    """May to October mean temperature (F) and total rain (inches) by year.

    A year needs at least 90 percent of its 184 days with both temperatures.
    Rain is the mean daily rain over days reported times 184.
    """
    d = pd.read_csv(ghcn(station), parse_dates=["DATE"])
    d = d[d.DATE.dt.month.between(5, 10)]
    d["t"] = (d.TMAX + d.TMIN) / 2
    g = d.groupby(d.DATE.dt.year)
    out = pd.DataFrame({"temp_f": g.t.mean(), "days": g.t.count(), "rain_in": g.PRCP.mean() * 184})
    return out[out.days >= min_days].drop(columns="days")


def ama_series(csv=RAW / "adwr_ama_supply_demand.csv") -> pd.DataFrame:
    """Municipal demand per person in the Tucson and Phoenix AMAs, with its parts.

    Demand is every municipal demand element of ADWR's accounting except the
    regulatory lost water line, which restates lost water for compliance.
    Population is large and small provider population plus residents on
    exempt wells.
    """
    d = pd.read_csv(csv, encoding="utf-8-sig")
    rows = []
    for city, ama in AMA.items():
        t = d[(d.AMA == ama) & (d.SECTOR == "Municipal")]
        p = t.pivot_table(index="YEAR", columns=["CATEGORY", "BUDGET ELEMENT"], values="QUANTITY",
                          aggfunc="sum")
        dem = p["Demand"].drop(columns=["Regulatory Lost and Unaccounted"], errors="ignore").fillna(0)
        pop = p["Population"][["Large Municipal Provider Population", "Small Municipal Provider Population",
                               "AMA Exempt Well Population"]].fillna(0).sum(axis=1)
        res = dem["Large Provider Residential Deliveries"]
        res_pop = p["Population"]["Large Municipal Provider Population"]
        for y in dem.index:
            rows.append({"city": city, "year": int(y),
                         "gpcd": dem.loc[y].sum() / pop[y] / AF_PER_GPCD_PERSON,
                         "res_gpcd": res[y] / res_pop[y] / AF_PER_GPCD_PERSON,
                         "population": pop[y], "demand_af": dem.loc[y].sum()})
    return pd.DataFrame(rows)


def el_paso_series() -> pd.Series:
    """El Paso Water's per capita consumption by calendar year (ACFR table B-3)."""
    pdf = _download(EP_ACFR, "epwater_acfr_fy2026.pdf")
    txt = pdf.with_suffix(".txt")
    if not txt.exists():
        subprocess.run(["pdftotext", "-layout", str(pdf), str(txt)], check=True)
    t = txt.read_text()
    i = t.index("Per Capita Consumption Data")
    block = t[i:t.index("gpcd=gallons per capita daily", i)]
    pairs = re.findall(r"\b((?:19|20)\d\d)\s+(\d{3})\b", block)
    s = pd.Series({int(y): float(v) for y, v in pairs}).sort_index()
    if not (s.index.min() <= 1985 and s.index.max() >= 2024):
        raise ValueError("El Paso table did not parse as expected")
    return s


def city_series() -> pd.DataFrame:
    """Annual use per person on the common measure, for every city that has one."""
    a = ama_series()[["city", "year", "gpcd"]]
    ep = el_paso_series()
    b = pd.DataFrame({"city": "El Paso", "year": ep.index, "gpcd": ep.values})
    c = pd.DataFrame({"city": "Albuquerque", "year": list(ABQ_GPCD), "gpcd": [float(v) for v in ABQ_GPCD.values()]})
    s = pd.concat([a, b, c], ignore_index=True)
    return s[s.year <= 2024]


def usgs_county() -> pd.DataFrame:
    """USGS public supply withdrawals per person served, every five years 1985 to 2015."""
    d = pd.read_csv(_download(USGS_PS, "usgs_public_supply_1985_2015.txt"), sep="\t", na_values=["#N/A"])
    rows = []
    for city, c in CITIES.items():
        x = d[(d.State == c["state"]) & (d["Area.Number"] == c["county"])]
        for _, r in x.iterrows():
            pop = r["PS.TOPop"] if pd.notna(r["PS.TOPop"]) else np.nansum([r["PS.GWPop"], r["PS.SWPop"]])
            w = np.nansum([r["PS.WGWFr"], r["PS.WGWSa"], r["PS.WSWFr"], r["PS.WSWSa"]])
            rows.append({"city": city, "year": int(r.Year), "gpcd": w / pop * 1000 if pop else np.nan})
    return pd.DataFrame(rows)


def cpi() -> pd.Series:
    """Yearly mean of the monthly index, 2010 to 2024."""
    p = DIR / "cpi_cuur0000sa0.json"
    if not p.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        for a, b in ((2010, 2019), (2015, 2024)):   # the keyless API serves ten years a call
            r = requests.post(CPI, json={"seriesid": ["CUUR0000SA0"], "startyear": str(a), "endyear": str(b)},
                              timeout=120)
            r.raise_for_status()
            rows += r.json()["Results"]["series"][0]["data"]
        p.write_text(json.dumps(rows))
    d = pd.DataFrame(json.loads(p.read_text()))
    d = d[d.period.str.match(r"M(0[1-9]|1[0-2])$")].drop_duplicates(["year", "period"])
    d["year"] = d.year.astype(int)
    d = d[d.year.between(2010, 2024)]
    d["value"] = d.value.astype(float)
    g = d.groupby("year").value
    if (g.count() < 12).any():
        raise ValueError("a CPI year is missing months")
    return g.mean()


def real_price() -> pd.DataFrame:
    """Real monthly bill at 100 gallons per person per day, in 2024 dollars."""
    c = cpi()
    rows = [{"city": city, "year": y, "price": bill * c[2024] / c[y]}
            for city, bills in COB_BILL_100.items() for y, bill in bills.items()]
    return pd.DataFrame(rows)


def pima_population() -> dict:
    """Pima County population, Census estimates 2020 to 2024 and OEO's medium series to 2060."""
    d = pd.read_csv(_download(CENSUS_V2024, "co-est2024-alldata.csv"), encoding="latin-1")
    r = d[(d.STATE == 4) & (d.COUNTY == 19)].iloc[0]
    est = {y: float(r[f"POPESTIMATE{y}"]) for y in range(2020, 2025)}
    oeo = pd.read_csv(OEO_CSV).set_index("year")["medium"]
    return {"estimates": est, "oeo_medium": {int(k): float(v) for k, v in oeo.items()}}


def housing_mix() -> dict:
    """People in occupied homes in Pima County by building type, ACS 2019 to 2023.

    Single family and mobile homes are the suburban class, buildings of two or
    more homes the core class. Boats, RVs and vans go with the suburban class.
    """
    p = _download(ACS_B25033, "acsdt5y2023-b25033.dat")
    d = pd.read_csv(p, sep="|", dtype=str)
    r = d[d.GEO_ID == "0500000US04019"].iloc[0]
    v = {k: float(r[f"B25033_E{k:03d}"]) for k in range(1, 14)}
    core = v[4] + v[5] + v[10] + v[11]
    total = v[1]
    return {"core": core / total, "suburb": (total - core) / total, "people": total}


if __name__ == "__main__":
    fetch()
    print(city_series().groupby("city").year.agg(["min", "max", "count"]))
