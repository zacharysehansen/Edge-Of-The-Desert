"""Physical recharge per zone 2011 to 2024, with credits kept apart (ticket 03).

Sources
- ADWR Recharge Dashboard table (fetch.recharge_dashboard): Tucson AMA water
  delivered to underground storage facilities (USFs), losses, credits, by year
  (1989 to 2019), water type and method. No facility names.
- ADWR USF outlines (fetch.recharge_facilities): every facility placed in a
  zone by a point inside its outline.
- CAP monthly delivery reports 2015 to 2018 (fetch.cap_monthly_reports): CAP
  water delivered to each named facility, used for the zone shares of CAP
  storage.
- CAP deliveries by recharge facility 2019 to 2024 (fetch.cap_facility_reports):
  CAP water delivered to each named facility, used to extend CAP storage past
  2019 and for the yearly zone shares.
- ADWR AMA supply and demand table: incidental recharge by sector.
- ADWR's records of storage and recovery at CAVSARP and SAVSARP by storage
  permit, 2011 to 2024 (fetch.adwr_clearwater, public records request of
  2026-12-07, received 2026-12-16): water delivered, physical losses, annual
  recovery, cut to the aquifer and credits recovered. Read by
  clearwater_records; used from the tenth budget revision on.

Rules
- Physical recharge at USFs = water delivered minus evaporation and other
  losses. Water "cut to the aquifer" earns no credit but is still physical
  recharge, so it stays in.
- Groundwater savings facilities (GSFs) store nothing: a farm uses CAP water
  in place of pumping, which already shows as lower pumping. GSF deliveries and
  all credits are separate series and are never added to physical recharge.
- CAP storage is split by each zone's share of CAP deliveries to named
  facilities in 2015 to 2018 (cap_zone_shares, ticket 03 series). The budget's
  test years use cap_zone_shares_by_year instead: each year's CAP deliveries
  from 2015 on, and for 2011 to 2014 a straight line from the ADWR model's 2010
  split to the 2015 split (decided 2026-12-06, before the test). Managed effluent recharge (in the Santa Cruz
  channel) is all river zone. Constructed effluent recharge is split by the
  permitted volume of active constructed effluent facilities. Surface water
  storage (Marana High Plains) is river zone.
- 2020 to 2024, past the dashboard: CAP storage is CAP's deliveries to the
  five named facilities times the 2015 to 2019 ratio of ADWR's physical CAP
  storage to those deliveries (about 0.98). Until 2026-12-06 it was recovered
  CAP times a storage to recovery ratio, which missed the shortage cuts from
  2022. Effluent storage is held at its 2017 to 2019 mean.
- Incidental recharge by sector (farm and turf return flow) is AMA wide in the
  supply and demand table, and is split by the same sector's pumping zone
  shares (ama_supply.zone_shares), since return flow happens where the water
  is used.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pandas as pd
from shapely.geometry import shape

from pipeline import zones

LOSSES = ("Evaporation Transpiration Losses", "Other Losses")
CAP_FACILITY_CODES = {
    "CAVSARP": "CAVSARP FULL SCALE USF",
    "SAVSARP": "SOUTHERN AVRA VALLEY STORAGE AND RECOVERY (SAVSRP)",
    "AVRP": "AVRA VALLEY RECHAGE PROJECT (FULL SCALE) USF",
    "LSCRP": "LOWER SANTA CRUZ REPLENISHMENT PROJECT USF",
    "PMRRP": "PIMA MINE ROAD FULL SCALE USF",
}
DASHBOARD_LAST_YEAR = 2019


def load_dashboard(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    return d[d.BASIN_CODE == "TUC"].rename(columns=str.lower)


def physical_storage(d: pd.DataFrame) -> pd.DataFrame:
    """Physical USF recharge by year and kind, acre feet (wide)."""
    u = d[d.category == "USF"].copy()
    u["kind"] = (u.dw_water_type.str.lower().str.replace(" existing managed", "")
                 .str.replace(" ", "_") + "_" + u.recharge_method.str.lower())
    sign = u.dw_recharge_element.map(lambda e: 1 if e == "Water Delivered" else
                                     (-1 if e in LOSSES else 0))
    u["af"] = u.quantity * sign
    out = u.groupby(["year", "kind"]).af.sum().unstack(fill_value=0.0)
    out.columns.name = None
    return out.drop(columns=[c for c in out.columns if c.endswith("not_applicable")], errors="ignore")


def side_series(d: pd.DataFrame) -> pd.DataFrame:
    """GSF deliveries and credits, never added to physical recharge."""
    gsf = d[(d.category == "GSF") & (d.dw_recharge_element == "Water Delivered")]
    cr = d[d.category == "Credits"]
    out = pd.DataFrame({"gsf_delivered": gsf.groupby("year").quantity.sum()})
    for e, g in cr.groupby("dw_recharge_element"):
        out[e.lower().replace(" ", "_")] = g.groupby("year").quantity.sum()
    return out.fillna(0.0)


def facility_zones(geojson: Path, zs: dict | None = None) -> pd.DataFrame:
    zs = zs or zones.load()
    rows = []
    for f in json.loads(Path(geojson).read_text())["features"]:
        p = f["properties"]
        pt = shape(f["geometry"]).representative_point()
        rows.append({"name": p["NAME"], "certificate": p["CERTIFICATE"], "status": p["STATUS"],
                     "water_type": p["WATER_TYPE"], "permitted_af": p["PERMITTED_VOLUME"],
                     "zone": zones.assign([pt.x], [pt.y], zs)[0]})
    return pd.DataFrame(rows).drop_duplicates(["name", "status"])


_CAP_LINE = re.compile(r"@\s*(" + "|".join(CAP_FACILITY_CODES) + r")\b(.*)$")


def parse_cap_lines(text: str, year: int) -> list[dict]:
    """'<customer> @ <code>' rows: 12 months, delivered total, scheduled total."""
    rows = []
    for line in text.splitlines():
        m = _CAP_LINE.search(line)
        if m:
            nums = [float(x.replace(",", "")) for x in re.findall(r"-?[\d,]+", m.group(2))]
            if len(nums) >= 13:
                rows.append({"year": year, "code": m.group(1), "line": line.strip()[:40],
                             "af": nums[12]})
    return rows


def cap_facility_deliveries(cap_dir: Path, years=range(2015, 2019)) -> pd.DataFrame:
    """CAP deliveries to named Tucson AMA facilities."""
    rows = []
    for y in years:
        pdf = Path(cap_dir) / f"monthly_delivery_report_{y}.pdf"
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True,
                             text=True, check=True).stdout
        rows += parse_cap_lines(txt, y)
    return pd.DataFrame(rows)


_CODES = "|".join(CAP_FACILITY_CODES)
_SUMMARY_ROW = re.compile(r"^\s*(" + _CODES + r")\s+[\d,]")
_BLOCK_START = re.compile(r"^\s*Tucson\s+(" + _CODES + r")\b")
_TOTAL_ROW = re.compile(r"^\s+Total\s")


def _numbers(line: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*", line)]


def parse_facility_report(text: str, year: int) -> list[dict]:
    """Delivered acre feet per Tucson AMA CAP facility from a 'deliveries by
    recharge facility' report. From 2023 the report opens with a summary row
    per facility. Before that each facility is a block of water users that
    ends in a Total row, inside the USF (underground storage facility) part."""
    lines = text.splitlines()
    summary = {}
    for line in lines:
        m = _SUMMARY_ROW.match(line)
        if m and m.group(1) not in summary and len(_numbers(line)) >= 13:
            summary[m.group(1)] = _numbers(line)[12]
    if summary:
        return [{"year": year, "code": c, "af": v} for c, v in summary.items()]
    rows, usf, code = [], False, None
    for line in lines:
        if "USF Deliveries" in line:
            usf = True
        elif "GSF Deliveries" in line:
            usf = False
        elif usf:
            m = _BLOCK_START.match(line)
            if m:
                code = m.group(1)
            if code and _TOTAL_ROW.match(line) and len(_numbers(line)) >= 13:
                rows.append({"year": year, "code": code, "af": _numbers(line)[12]})
                code = None
    return rows


def cap_facility_reports(cap_dir: Path, years=range(2019, 2025)) -> pd.DataFrame:
    """CAP deliveries to named Tucson AMA facilities from the facility reports."""
    rows = []
    for y in years:
        pdf = Path(cap_dir) / f"deliveries_by_recharge_facility_{y}.pdf"
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True,
                             text=True, check=True).stdout
        rows += parse_facility_report(txt, y)
    return pd.DataFrame(rows)


def facility_zone_of(fz: pd.DataFrame) -> dict:
    return {code: fz.loc[fz.name == name, "zone"].iloc[0] for code, name in CAP_FACILITY_CODES.items()}


def cap_zone_shares_by_year(deliv: pd.DataFrame, fz: pd.DataFrame, share_2010: pd.Series,
                            first=2011, last=2024) -> pd.DataFrame:
    """Zone shares of CAP storage for each test year (rows year, columns zone).

    2015 on: that year's CAP deliveries to named facilities. 2011 to 2014, when
    CAP's reports lump Tucson Water's own deliveries, go in a straight line from
    the ADWR model's 2010 split (share_2010) to the 2015 split.
    """
    t = (deliv.assign(zone=deliv.code.map(facility_zone_of(fz)))
         .groupby(["year", "zone"]).af.sum().unstack(fill_value=0.0))
    t = t.div(t.sum(axis=1), axis=0)
    cols = sorted(set(t.columns) | set(share_2010.index))
    t = t.reindex(columns=cols, fill_value=0.0)
    a = share_2010.reindex(cols, fill_value=0.0)
    b = t.loc[2015]
    for y in range(first, 2015):
        f = (y - 2010) / (2015 - 2010)
        t.loc[y] = (1 - f) * a + f * b
    return t.sort_index().loc[first:last]


def cap_zone_shares(deliv: pd.DataFrame, fz: pd.DataFrame) -> pd.Series:
    t = deliv.assign(zone=deliv.code.map(facility_zone_of(fz))).groupby("zone").af.sum()
    return t / t.sum()


def effluent_constructed_shares(fz: pd.DataFrame) -> pd.Series:
    e = fz[(fz.status == "Active") & fz.water_type.str.contains("Effluent")
           & ~fz.name.str.contains("MANAGED|HERITAGE")]
    t = e.groupby("zone").permitted_af.sum()
    return t / t.sum()


def extend(phys: pd.DataFrame, cap_delivered: pd.Series, last=2024) -> pd.DataFrame:
    """Carry physical storage past the dashboard's last year (rules in module doc).

    cap_delivered: CAP's deliveries to the five named Tucson AMA facilities by
    year. CAP storage after the dashboard is those deliveries times the
    dashboard's ratio of physical CAP storage to them in the years both exist.
    """
    both = phys.index.intersection(cap_delivered.index)
    ratio = phys.loc[both, "cap_constructed"].sum() / cap_delivered.loc[both].sum()
    hold = phys.loc[2017:DASHBOARD_LAST_YEAR].mean()
    years = range(DASHBOARD_LAST_YEAR + 1, last + 1)
    ext = pd.DataFrame({c: [hold[c]] * len(years) for c in phys.columns}, index=years)
    ext["cap_constructed"] = cap_delivered.reindex(years).values * ratio
    out = pd.concat([phys, ext])
    out.attrs["cap_storage_to_delivered"] = ratio
    out.attrs["ratio_years"] = (int(both.min()), int(both.max()))
    return out

def zone_recharge(phys: pd.DataFrame, cap_sh: pd.Series, eff_sh: pd.Series) -> pd.DataFrame:
    """Long table year, zone, term, af of physical USF recharge."""
    split = {"cap_constructed": cap_sh, "effluent_constructed": eff_sh,
             "effluent_managed": pd.Series({"river": 1.0}),
             "surface_water_constructed": pd.Series({"river": 1.0})}
    rows = []
    for kind, sh in split.items():
        if kind not in phys:
            continue
        for y, v in phys[kind].items():
            for z, s in sh.items():
                rows.append({"year": int(y), "zone": z, "term": f"recharge_usf_{kind}", "af": v * s})
    return pd.DataFrame(rows)


def incidental(d_sd: pd.DataFrame, years=(2011, 2024)) -> pd.DataFrame:
    """AMA incidental recharge by sector from the supply and demand table (wide).

    Agriculture reports "Lagged" (reaching the water table that year) and
    "Total" through 2016, nothing for 2018 to 2019, and one value from 2020 that
    runs at the Lagged level, so Lagged is used and 2017 to 2019 are
    interpolated. Industrial is reported only from 2020 and is back filled with
    its 2020 to 2022 mean.
    """
    i = d_sd[d_sd.category == "Incidental Recharge"]
    piv = i.pivot_table(index="year", columns=["sector", "element"], values="af", aggfunc="sum")
    idx = pd.Index(range(years[0], years[1] + 1), name="year")

    def col(sector, element):
        return piv[(sector, element)] if (sector, element) in piv else pd.Series(dtype=float)

    ag = col("Agricultural", "Incidental Recharge Lagged").combine_first(
        col("Agricultural", "Incidental Recharge"))
    ag = ag.reindex(sorted(set(ag.index) | set(idx))).interpolate(limit_area="inside").reindex(idx)
    ind = col("Industrial", "Incidental Recharge").reindex(idx)
    ind = ind.fillna(ind.loc[2020:2022].mean())
    out = pd.DataFrame({"agricultural": ag,
                        "indian": col("Indian", "Incidental Recharge").reindex(idx),
                        "industrial": ind,
                        "municipal": col("Municipal", "Incidental Recharge").reindex(idx)})
    return out.interpolate(limit_area="inside").ffill().bfill()


def zone_incidental(inc: pd.DataFrame, pump_shares: pd.DataFrame, years=(2011, 2024)) -> pd.DataFrame:
    sector_of = {"agricultural": "agriculture", "indian": "agriculture",
                 "municipal": "municipal", "industrial": "industrial_other"}
    rows = []
    for col in inc.columns:
        sh = pump_shares[pump_shares.sector == sector_of[col]]
        for y, v in inc[col].loc[years[0]:years[1]].items():
            for _, r in sh.iterrows():
                rows.append({"year": int(y), "zone": r.zone, "term": f"recharge_incidental_{col}",
                             "af": v * r.share})
    return pd.DataFrame(rows)


# ADWR's CAVSARP and SAVSARP workbook (fetch.adwr_clearwater). Sheets 2011 and
# 2012 were compiled by hand before ADWR's database and have their own headers;
# sheets 2013 to 2024 are database exports in which a row whose YR is earlier
# than the sheet's year only carries a balance forward and has no activity.
CLEARWATER_SITES = {"578806": "CAVSARP", "211276": "SAVSARP", "562029": "CAVSARP"}
_OLD = {"LTSA Holder": "holder", "WSP Number (e = expired)": "permit",
        "Facility Permit Number (e = expired)": "facility", "Type of Water Stored": "water_type",
        "Recoverable Water Entering Facility": "delivered", "Physical Losses": "loss",
        "Annual Recovery": "annual_recovery", "Cut to the Aquifer": "cut",
        "LTS Credits Recovered": "lts_recovery", "Other Debits": "other_debit"}
_NEW = {"LTSA_HOLDER": "holder", "STORAGE_PERMIT": "permit", "DELIVERY_FACILITY": "facility",
        "WATER_TYPE": "water_type", "Recoverable Water Delivered": "delivered",
        "Water Delivered": "delivered", "PHYSICAL_LOSS": "loss", "ANNUAL_RECOVERY": "annual_recovery",
        "CUT_TO_AQUIFER": "cut", "LTS_RECOVERY": "lts_recovery", "OTHER_DEBIT": "other_debit"}
CLEARWATER_VOLUMES = ["delivered", "loss", "annual_recovery", "cut", "lts_recovery", "other_debit"]


def clearwater_sheet(rows: list[tuple], year: int) -> pd.DataFrame:
    """One year's sheet (rows as read, header first) as one row per storage permit with activity."""
    head = [str(h).strip() if h is not None else "" for h in rows[0]]
    names = _OLD if year <= 2012 else _NEW
    d = pd.DataFrame([r for r in rows[1:] if any(v is not None for v in r)], columns=head)
    if year >= 2013:
        d = d[pd.to_numeric(d["YR"], errors="coerce") == year]
    if year >= 2013:  # one account (Vail, 2021) has no holder name; its permit holder stands in
        d["LTSA_HOLDER"] = d["LTSA_HOLDER"].fillna(d["WSP_HOLDER"])
    d = d.rename(columns={k: v for k, v in names.items() if k in d.columns})
    d = d[d.holder.notna() & (d.holder.astype(str).str.strip() != "")].copy()
    for c in CLEARWATER_VOLUMES:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    code = d.permit.astype(str).str.extract(r"73-(\d{6})")[0]
    d["site"] = code.map(CLEARWATER_SITES)
    d["tucson_water"] = d.holder.astype(str).str.upper().str.contains("TUCSON")
    d["year"] = year
    return d[["year", "site", "holder", "tucson_water", "permit", "water_type"] + CLEARWATER_VOLUMES]


def clearwater_records(xlsx: Path, years=range(2011, 2025)) -> pd.DataFrame:
    """Every storage permit row with activity at CAVSARP and SAVSARP, 2011 to 2024."""
    import openpyxl

    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    out = pd.concat([clearwater_sheet(list(wb[str(y)].iter_rows(values_only=True)), y) for y in years],
                    ignore_index=True)
    assert out.site.notna().all(), out[out.site.isna()]
    assert (out.water_type == "CAP").all()
    return out


def clearwater_annual(rec: pd.DataFrame) -> pd.DataFrame:
    """Per year: CAP delivered, physical recharge (delivered less physical losses)
    and Tucson Water's annual recovery at the two facilities, acre feet."""
    g = rec.groupby("year")
    tw = rec[rec.tucson_water].groupby("year")
    out = pd.DataFrame({"delivered": g.delivered.sum(), "loss": g.loss.sum(),
                        "cut": g.cut.sum(), "annual_recovery": g.annual_recovery.sum(),
                        "lts_recovery": g.lts_recovery.sum(),
                        "tw_annual_recovery": tw.annual_recovery.sum(),
                        "tw_lts_recovery": tw.lts_recovery.sum()})
    out["physical"] = out.delivered - out.loss
    for s in ("CAVSARP", "SAVSARP"):
        out[f"physical_{s.lower()}"] = (rec[rec.site == s].groupby("year")
                                        .apply(lambda x: (x.delivered - x.loss).sum(), include_groups=False))
    return out.fillna(0.0)
