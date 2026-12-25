"""The one rerun of the groundwater test: does ADWR's Tucson model reproduce the 2011 to 2024 rise near city wells?

The rule and the pass mark (23 to 39 feet) are in DESIGN_NOTES.md, "Groundwater rerun", written before the run.
Run from the repo root:
    python -m rule_tests.groundwater_rerun check          show the inputs only
    python -m rule_tests.groundwater_rerun run WORKDIR    run the model and score it
"""
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import flopy
import numpy as np
import openpyxl
import pandas as pd
import pyproj

RAW = Path("data/raw/v5")
MODEL = RAW / "adwr_tucson_model/tuc2010/Input"
YEARS = range(2011, 2025)
FT3, CELL = 43560.0, 2640.0**2
AVRA = (slice(45, 66), slice(20, 37))
SWEETWATER = (slice(43, 48), slice(52, 56))
SANTA_CRUZ_FIELD = (slice(69, 77), slice(62, 63))
CAVSARP, SAVSARP = (slice(49, 54), slice(26, 30)), (slice(58, 62), slice(30, 33))
PIMA_MINE = (slice(81, 84), slice(62, 63))
SX_FARM, SX_PROJECT = (slice(66, 72), slice(55, 58)), (slice(77, 79), slice(55, 57))
OTHER_STORAGE = [(slice(26, 28), slice(32, 34)), (slice(44, 47), slice(53, 56))]
# CAP delivery reports, acre feet. 2011 to 2014: everyone but Tucson (tribe, AWBA, Spanish Trail).
PIMA_MINE_OTHERS = {2011: 4500 + 180, 2012: 3000 + 601 + 180, 2013: 2067 + 180, 2014: 2400 + 2044 + 180}
PIMA_MINE_TOTAL = {2015: 16500 + 500 + 50 + 1300 + 1394, 2016: 25000 + 1000 + 50, 2017: 23984 + 100 + 1490, 2018: 25800,
                   2019: 22511, 2020: 26550, 2021: 22385, 2022: 18078, 2023: 21971, 2024: 22001}
TUCSON_RIVER_WATER = {2011: 124203, 2012: 144172, 2013: 144172, 2014: 142315}
TUCSON_AT_BKW = np.mean([10887, 7520, 9698, 8742 + 472])
SAN_XAVIER = {2011: 5706, 2012: 6428, 2013: 7878, 2014: 7528, 2015: 7667, 2016: 7148, 2017: 5407, 2018: 7764}
SCHUK_TOAK = {2011: 12855, 2012: 13895, 2013: 10824, 2014: 12750, 2015: 10615, 2016: 10464, 2017: 10224, 2018: 11426}
FARM_SOAK = 0.25
# Tucson's own well file is cut short in these years, so what it recovered is worked out from its neighbors.
CUT_SHORT = (2016, 2017, 2022, 2023, 2024)
TUCSON_SUPPLIED_2024 = 92700  # Arizona Daily Star, data/documents/news/star_lost_water.html


def cell(lon, lat):
    to = pyproj.Transformer.from_crs("EPSG:4326", "+proj=utm +zone=12 +ellps=GRS80 +units=us-ft", always_xy=True)
    x, y = to.transform(np.asarray(lon, float), np.asarray(lat, float))
    return 129 - ((y - 11494611.8537) // 2640).astype(int), ((x - 1488661.47638) // 2640).astype(int)


def load():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return flopy.modflow.Modflow.load("tuc4010.nam", model_ws=str(MODEL), version="mfnwt", check=False,
                                          load_only=["dis", "bas6", "rch", "wel", "upw", "evt", "chd", "nwt"])


def inside(d, box):
    r, c = box
    return d.r.between(r.start, r.stop - 1) & d.c.between(c.start, c.stop - 1)


def adwr_wells() -> pd.DataFrame:
    rows, year = [], None
    for line in open(MODEL / "tuc2010q10.wel", errors="replace"):
        q = re.match(r"\s*\d+\s+.*Stress Period\s+(\d+)", line)
        if q:
            year = 1939 + int(q[1])
            continue
        p = line.split()
        if year == 2010 and len(p) >= 4 and all(z.isdigit() for z in p[:3]):
            well = re.search(r"\d+", " ".join(p[5:]))
            rows.append((int(p[0]) - 1, int(p[1]) - 1, int(p[2]) - 1, p[4], well[0].zfill(6) if well else "",
                         -float(p[3]) * 365 / FT3))
    return pd.DataFrame(rows, columns=["l", "r", "c", "tag", "id", "af"])


def tucson_wells() -> pd.DataFrame:
    w = pd.read_excel(RAW / "adwr_withdrawals_prr/120726Hansen2_tucson_water_wells_2007-2025.xlsx")
    w["id"] = w.RWL_WELL_REGISTRY_ID.astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    return w


def avra_storage():
    book = openpyxl.load_workbook(RAW / "adwr_recharge_prr/120726Hansen_2011-2024_CAVSARP_SAVSARP.xlsx", data_only=True)
    stored, recovered, tucson = {}, {}, {}
    for ws in book:
        if ws.title == "Notes":
            continue
        rows = [q for q in ws.iter_rows(values_only=True) if any(z is not None for z in q)]
        top = next(i for i, q in enumerate(rows) if any("HOLDER" in str(z).upper() for z in q))
        h = [str(z).upper().replace("_", " ") for z in rows[top]]

        def at(test, h=h):
            return next(i for i, z in enumerate(h) if test(z))
        came = at(lambda z: "WATER ENTERING" in z or "WATER DELIVERED" in z)
        lost, yearly = at(lambda z: "PHYSICAL" in z), at(lambda z: "ANNUAL" in z)
        credits = at(lambda z: "LTS" in z and "RECOVER" in z)
        site = at(lambda z: z.startswith("FACILITY PERMIT") or z == "DELIVERY FACILITY")
        year = int(re.search(r"20\d\d", ws.title)[0])

        def num(q, i, year=year):
            """The amount in one cell. An empty cell or a dash means none; any other text stops the run."""
            if isinstance(q[i], (int, float)):
                return q[i]
            if q[i] is None or str(q[i]).strip() in ("", "-"):
                return 0
            raise ValueError(f"{year}: not an amount: {q[i]!r}")
        body = rows[top + 1:]
        if str(body[0][came]).strip() == "(+)":  # a second header row with the sign of each column
            body = body[1:]
        for q in body:
            k = {"578806": "CAV", "211276": "SAV"}.get(re.sub(r"^7\d-", "", str(q[site]))[:6])
            v = num(q, came) - num(q, lost)
            if k:
                stored[year, k] = stored.get((year, k), 0) + v
            elif v:
                raise ValueError(f"storage with no known site in {year}: {q[site]} {v}")
            recovered[year] = recovered.get(year, 0) + num(q, yearly) + num(q, credits)
            if any("TUCSON" in str(z).upper() for z in q[:7]):
                tucson[year] = tucson.get(year, 0) + num(q, came)
    return stored, recovered, tucson


def inputs() -> dict:
    a = pd.read_csv(RAW / "adwr_ama_supply_demand.csv", encoding="utf-8-sig")
    a = a[(a.AMA == "TUCSON AMA") & (a.CATEGORY == "Supply")]

    def total(sectors, kinds):
        s = a[a.SECTOR.isin(sectors) & a["BUDGET ELEMENT"].isin(kinds)].groupby("YEAR").QUANTITY.sum()
        if not all(s.get(y, 0) > 0 for y in (2010, *YEARS)):
            raise ValueError(f"blank year in ADWR totals for {sectors} {kinds}")
        return s
    stored, avra, tucson = avra_storage()
    t = pd.DataFrame({
        "towns": total(["Municipal"], ["Groundwater", "Remediation water"]),
        "farms": total(["Agricultural"], ["Groundwater"]),
        "industry": total(["Industrial"], ["Groundwater", "Poor Quality GW"]),
        "recovered_cap": total(["Municipal"], ["Recovered CAP"]),
        "recovered_recycled": total(["Municipal"], ["Recovered Effluent"]),
        "tribal_river": total(["Indian"], ["CAP"])}).loc[2010:2024]
    t["recovered_avra"] = pd.Series(avra)
    city = tucson_wells()
    river = city[city["Water Type"] == "CAP WATER RECOVERED"].groupby("Reporting Year").Pumpage.sum()
    own = city[city["Movement Type"] == "WITHDRAWAL"].groupby("Reporting Year").Pumpage.sum()
    whole = pd.Series({y: max(river.get(y, 0), avra[y]) for y in YEARS if y not in CUT_SHORT}, dtype=float)
    whole[2024] = TUCSON_SUPPLIED_2024 - own[2024]
    t["tucson_recovered"] = whole.reindex(list(YEARS)).interpolate(method="index")
    extra = (t.tucson_recovered - t.recovered_avra).loc[2018:2021].mean()
    t["santa_cruz_field"] = (t.tucson_recovered - t.recovered_avra).clip(lower=0)
    t.loc[list(CUT_SHORT), "santa_cruz_field"] = extra
    t["recovered_avra"] = t.tucson_recovered - t.santa_cruz_field
    t["recovered_rest"] = t.recovered_cap - t.tucson_recovered
    t["cavsarp"] = pd.Series({y: stored[y, "CAV"] for y in YEARS})
    t["savsarp"] = pd.Series({y: stored[y, "SAV"] for y in YEARS})
    pima = dict(PIMA_MINE_TOTAL)
    for y, others in PIMA_MINE_OTHERS.items():
        pima[y] = TUCSON_RIVER_WATER[y] - tucson[y] - TUCSON_AT_BKW + others
    t["pima_mine"] = pd.Series(pima)
    share = np.mean([SAN_XAVIER[y] / (SAN_XAVIER[y] + SCHUK_TOAK[y]) for y in SAN_XAVIER])
    t["san_xavier_soak"] = t.tribal_river * share * FARM_SOAK
    amounts = t.loc[2011:].drop(columns="santa_cruz_field")
    if t.loc[2011:].isna().any().any() or (amounts <= 0).any().any():
        raise ValueError(f"blank or impossible input\n{t}")
    return {"totals": t, "tucson_at_avra_sites": tucson}


def patterns(t: pd.DataFrame) -> dict:
    w, city = adwr_wells(), tucson_wells()
    if (w[w.tag == "MR"].id == "").any():
        raise ValueError("recovery well without a number in ADWR's 2010 file")
    named = set(city.id) - {"000000"}
    rec = w[w.tag == "MR"]
    avra, sweet = inside(rec, AVRA), inside(rec, SWEETWATER)
    field = inside(rec, SANTA_CRUZ_FIELD)
    rest = ~avra & ~sweet & ~field & ~rec.id.isin(named)
    cells = lambda d: d.groupby(["l", "r", "c"]).af.sum()  # noqa: E731
    return {"wells": w, "city": city, "avra": cells(rec[avra]), "sweetwater": cells(rec[sweet]), "rest": cells(rec[rest]),
            "field": cells(rec[field]),
            "farms": cells(w[w.tag == "AG"]), "inflow": cells(w[w.tag == "UF"]), "towns": cells(w[w.tag == "MU"]),
            "industry": cells(w[w.tag.isin(["ID", "IM", "TF", "HT", "SG", "PQ", "DW"])])}


def check() -> None:
    t = inputs()["totals"]
    print(t.round().astype("Int64").to_string())
    p = patterns(t)
    for k in ("avra", "sweetwater", "field", "rest"):
        print("2010 recovery pattern", k, round(p[k].sum()), "acre feet in", len(p[k]), "cells")


def build_and_run(work: Path) -> None:
    m, t = load(), inputs()["totals"]
    p = patterns(t)
    n0 = m.dis.nper
    if n0 != 71:
        raise ValueError(f"expected 71 yearly periods, got {n0}")
    ib, act = m.bas6.ibound.array, (m.bas6.ibound.array > 0).any(0)
    city = p["city"][p["city"]["Movement Type"] == "WITHDRAWAL"].copy()
    reg = json.load(open(RAW / "wells55/tucson_ama.json"))
    reg = reg["features"] if isinstance(reg, dict) else reg
    xy = {q["attributes"]["REGISTRY_ID"].zfill(6): q["geometry"] for q in reg if q.get("geometry")}
    city["r"], city["c"] = cell([xy[i]["x"] for i in city.id], [xy[i]["y"] for i in city.id])
    by_year = {y: v.groupby(["r", "c"]).Pumpage.sum() for y, v in city.groupby("Reporting Year")}
    town_wells = p["wells"][p["wells"].tag.isin(["MU", "MR"])]
    layers = town_wells.groupby(["r", "c"]).l.agg(lambda q: q.mode()[0])

    def layer(r, c):
        if (r, c) in layers.index:
            return layers[r, c]
        k = min((abs(i - r) + abs(j - c), v) for (i, j), v in layers.items())[1]
        return k if ib[k, r, c] > 0 else int(np.argmax(ib[:, r, c] > 0))
    others = p["towns"].copy()
    for (i, j), v in by_year[2010].items():
        for q in [q for q in others.index if q[1:] == (i, j)]:
            d = min(v, others[q])
            others[q] -= d
            v -= d
    rate = lambda k, d=365.25: m.rch.rech[k].array * CELL * d / FT3  # noqa: E731
    r2010 = rate(70, 365)
    natural = np.mean([rate(k) for k in range(61, 71)], 0)
    before = np.mean([rate(k) for k in range(30, 45)], 0)
    for b in [*OTHER_STORAGE, SX_PROJECT]:
        natural[b] = r2010[b]
    river_free = (rate(68) > 0) & (rate(55) < rate(68))
    farm = np.zeros_like(natural)
    farm[SX_FARM] = np.clip(rate(68) - rate(55), 0, None)[SX_FARM] * act[SX_FARM] * river_free[SX_FARM]

    def recharge(y):
        o = natural.copy()
        for k, b in {"cavsarp": CAVSARP, "savsarp": SAVSARP, "pima_mine": PIMA_MINE}.items():
            e = np.clip(r2010[b] - before[b], 0, None) * act[b]
            o[b] = np.minimum(before[b], r2010[b]) + t.loc[y, k] * e / e.sum()
        return o + farm / farm.sum() * t.loc[y, "san_xavier_soak"]

    def wells(y):
        own, v = by_year[y], t.loc[y]
        parts = [others * (v.towns - own.sum()) / others.sum(), p["farms"] * v.farms / t.farms[2010],
                 p["industry"] * v.industry / t.industry[2010], p["inflow"],
                 p["avra"] * v.recovered_avra / p["avra"].sum(),
                 p["sweetwater"] * v.recovered_recycled / p["sweetwater"].sum(),
                 p["field"] * v.santa_cruz_field / p["field"].sum(),
                 p["rest"] * v.recovered_rest / p["rest"].sum()]
        d = pd.concat(parts).groupby(level=[0, 1, 2]).sum().to_dict()
        for (i, j), a in own.items():
            k = (layer(i, j), i, j)
            d[k] = d.get(k, 0) + a
        z = np.zeros(len(d), dtype=m.wel.dtype).view(np.recarray)
        for n, ((k, i, j), a) in enumerate(d.items()):
            z[n]["k"], z[n]["i"], z[n]["j"], z[n]["flux"] = k, i, j, -a * FT3 / 365.25
        return z
    rech = {k: m.rch.rech[k].array for k in range(n0)} | {
        n0 + n: recharge(y) * FT3 / CELL / 365.25 for n, y in enumerate(YEARS)}
    wel = {k: m.wel.stress_period_data[k] for k in range(n0)} | {n0 + n: wells(y) for n, y in enumerate(YEARS)}
    d, new = m.dis, len(YEARS)
    dis = dict(nlay=d.nlay, nrow=d.nrow, ncol=d.ncol, nper=n0 + new, delr=d.delr.array, delc=d.delc.array,
               laycbd=d.laycbd.array, top=d.top.array, botm=d.botm.array, perlen=[*d.perlen.array, *[365.25] * new],
               nstp=[*d.nstp.array, *[12] * new], tsmult=[*d.tsmult.array, *[1.0] * new],
               steady=[*d.steady.array, *[False] * new], itmuni=d.itmuni, lenuni=d.lenuni, unitnumber=d.unit_number[0])
    wk = dict(dtype=m.wel.dtype, options=m.wel.options, unitnumber=m.wel.unit_number[0])
    rk = dict(nrchop=m.rch.nrchop, unitnumber=m.rch.unit_number[0])
    for name in ("DIS", "WEL", "RCH", "OC"):
        if m.get_package(name) is not None:
            m.remove_package(name)
    fm = flopy.modflow
    fm.ModflowDis(m, **dis)
    fm.ModflowWel(m, ipakcb=0, stress_period_data=wel, **wk)
    fm.ModflowRch(m, ipakcb=0, rech=rech, **rk)
    steps = m.dis.nstp.array
    fm.ModflowOc(m, stress_period_data={(k, steps[k] - 1): ["save head"] for k in range(m.dis.nper)})
    for package in (m.upw, m.chd, m.evt):
        package.ipakcb = 0
    work.mkdir(parents=True, exist_ok=False)
    m.change_model_ws(str(work), reset_external=True)
    m.write_input()
    nam = work / "tuc4010.nam"
    keep = [("OC 22 " + x.split()[-1]) if x.startswith("OC") else x for x in nam.read_text().splitlines()
            if x.split() and x.split()[0] in ("LIST", "DIS", "BAS6", "UPW", "WEL", "EVT", "CHD", "RCH", "NWT", "OC")]
    nam.write_text("\n".join([*keep, "DATA(BINARY) 51 heads.hds REPLACE"]) + "\n")
    q = subprocess.run([str(Path(".venv/modflow/mfnwt").resolve()), "tuc4010.nam"], cwd=work, capture_output=True, text=True)
    if "Normal termination" not in q.stdout:
        raise RuntimeError(f"the model stopped early: {q.stdout[-400:]}")
    score(work)


def score(work: Path) -> None:
    ids = pd.read_csv(RAW / "gwsi/wells_near_city_pumping.csv").well
    tables = RAW / "gwsi/Data_Tables"
    s = pd.read_excel(tables / "GWSI_SITES.xlsx", usecols=["SITE_WELL_SITE_ID", "SITE_LATITUDE_DECIMAL",
                                                          "SITE_LONGIT_DECIMAL"]).set_index("SITE_WELL_SITE_ID").loc[ids]
    v = pd.read_excel(tables / "GWSI_WW_LEVELS.xlsx", usecols=[0, 2, 3, 7])
    v.columns = ["id", "date", "depth", "remark"]
    v = v[v.id.isin(ids) & v.remark.isna() & (v.depth > 0)].copy()
    v["date"] = pd.to_datetime(v.date, errors="coerce")
    v = v.dropna(subset=["date"])
    v["t"] = v.date.dt.year + (v.date.dt.dayofyear - 1) / 365.25
    r, c = cell(-s.SITE_LONGIT_DECIMAL.abs(), s.SITE_LATITUDE_DECIMAL)
    h, when, level = flopy.utils.HeadFile(str(work / "heads.hds")), [], []
    for step in h.get_kstpkper():
        if 1940 + step[1] < 2004:
            continue
        q = h.get_data(kstpkper=step)[:, r, c].astype(float)
        q[(q < 500) | (q > 9000)] = np.nan
        top = q[0].copy()
        for k in q[1:]:
            top = np.where(np.isnan(top), k, top)
        when.append(1941.0 + step[1])
        level.append(top)
    level = np.array(level)
    if len(when) != 21:
        raise ValueError(f"expected 21 years of levels, got {len(when)}")
    place, out = {k: i for i, k in enumerate(ids)}, []
    for k, g in v.groupby("id"):
        a, b = g[(g.t - 2011).abs() <= 0.75], g[(g.t - 2024).abs() <= 0.75]
        if len(a) and len(b):
            x, y = a.iloc[(a.t - 2011).abs().argmin()], b.iloc[(b.t - 2024).abs().argmin()]
            at = lambda t, i=place[k]: np.interp(t, when, level[:, i])  # noqa: E731
            out.append((k, x.depth - y.depth, at(y.t) - at(x.t)))
    d = pd.DataFrame(out, columns=["well", "measured", "model"])
    print("wells with both readings", len(d), "not usable in the model", d.model.isna().sum())
    d = d.dropna()
    rise = d.model.median()
    print(f"median rise measured {d.measured.median():.1f} ft, model {rise:.1f} ft, "
          f"typical miss {(d.model - d.measured).abs().median():.1f}, correlation {d.measured.corr(d.model):.2f}")
    print("PASS" if 23 <= rise <= 39 else "FAIL", "(pass mark 23 to 39)")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        build_and_run(Path(sys.argv[2]))
