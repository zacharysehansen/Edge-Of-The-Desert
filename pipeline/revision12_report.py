"""Twelfth revision: Tucson Water's groundwater pumping placed by its well records.

Run with  python -m pipeline.revision12_report  (after revision10_report, two_zone_check).

RULE, fixed before the run (2026-12-23).

Why. ADWR's yearly totals give municipal groundwater pumping for the whole
AMA, not by place. The test years split it among the zones by the 2006 to 2010
shares of ADWR's model, and 2006 comes before most of Tucson Water's Avra
Valley pumping was reported as recovered CAP. Those shares put 21 percent of
municipal groundwater in Avra Valley.

Data. ADWR's records for public records request 120726Hansen(2), received
2026-12-23 (fetch.adwr_tucson_water_wells): Tucson Water's reported water by
registered well and year. The groundwater withdrawal rows (2007 to 2025) are
used. Wells are placed by the coordinates of ADWR's well registry (wells55).

Data check, before this rule. 721 rows, none empty, negative or duplicated;
all 142 wells are in the registry. In 2007 to 2009 every acre foot of the
groundwater rows lies within one cell of municipal pumping of at least that
size in ADWR's model (2010: 93 percent, all of it counting every municipal
tag). The recovery rows are NOT usable: recovery by well stops in 2009, and
the yearly recovered total falls below the Clearwater records in 2013, 2016,
2017 and 2024 and is missing in 2022 and 2025. No recovery row is used, and
recovery stays as the tenth revision has it. The file starts in 2007 although
its name says 2006. The zone totals were read before this rule was written; no
water levels were run.

Change. Start from the tenth revision's inputs. For each test year, municipal
groundwater pumping (term pumping_municipal, AMA total T) becomes, per zone,
Tucson Water's withdrawals there plus the other providers' share: T less
Tucson Water's total, split by where the other providers pumped in 2007 to
2010, the model's municipal pumping less Tucson Water's records, both summed
over those four years. Pumping outside the zones takes its part the same way.
T, recovery, every other sector and recharge are unchanged. Calibration years
are unchanged (they already hold ADWR's model's own wells), and the parameters
are the two zone budget's (asserted). Note before any score was read: the 2010
measurement gives 3 percent of its weight to 2011, so refitting on these inputs
would move the parameters slightly (city specific yield 0.1403 either way,
Avra Valley 0.1388 to 0.1389). They are held as fitted, not refitted.

Adoption. As for the tenth revision: the twelfth replaces it if criteria two
and four pass. The fit to the test years is reported and does not decide,
since these inputs are measured where the tenth's are estimated.

Reported, not part of the rule: the other providers' split from 2010 alone.

RESULT (2026-12-23): criteria two and four pass, so the twelfth replaces the
tenth. Avra Valley rises 29.0 ft over 2011 to 2024 (tenth 28.1, measured 10.0)
with a yearly error of 1.418 ft (1.356), the city 10.4 (10.7, measured 7.3)
with 0.753 (0.758). Criterion one still fails in both zones.

Writes publication/generated/revision12_scores.csv, revision12_pumping.csv and
revision12_numbers.tex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import ama_supply as a, budget as B, fetch, wells55
from pipeline import validation as V
from pipeline.paths import GENERATED

TEST = V.TEST
SPLIT_YEARS = (2007, 2010)
PLACES = list(B.ZONES) + [""]
COLUMNS = {"Reporting Year": "year", "PROGRAM": "program", "Right Type": "right", "Pumpage": "af",
           "RWL_WELL_REGISTRY_ID": "well", "NAME": "name", "Water Type": "water", "Movement Type": "move"}


def withdrawals(path=None) -> pd.DataFrame:
    """Tucson Water's groundwater withdrawals: year, well, af. Fails on an invalid record."""
    d = pd.read_excel(path or fetch.adwr_tucson_water_wells(), dtype={"RWL_WELL_REGISTRY_ID": str})
    if set(d.columns) != set(COLUMNS):
        raise ValueError(f"unexpected columns {list(d.columns)}")
    d = d.rename(columns=COLUMNS)
    if d.empty or d.isna().any().any():
        raise ValueError("empty workbook or missing values")
    d = d[(d.water == "GROUNDWATER") & (d.move == "WITHDRAWAL")].copy()
    d["well"] = d.well.astype(int)
    if (d.af < 0).any() or (d.well <= 0).any() or d.duplicated(["year", "well"]).any():
        raise ValueError("negative pumping, a row without a well, or a repeated well and year")
    missing = set(range(SPLIT_YEARS[0], TEST[1] + 1)) - set(d.year)
    if missing:
        raise ValueError(f"no withdrawals in {sorted(missing)}")
    return d[["year", "well", "af"]].reset_index(drop=True)


def by_zone() -> pd.DataFrame:
    """Tucson Water's groundwater withdrawals by year and zone ('' outside the zones), acre feet."""
    d = withdrawals()
    w = wells55.load()
    w["well"] = pd.to_numeric(w.registry_id).astype(int)
    w = w[w.well.isin(d.well) & w.lon.notna()]
    if (w.groupby("well").zone.nunique() > 1).any():
        raise ValueError("a well with two zones in the registry")
    zone = w.drop_duplicates("well").set_index("well").zone
    if set(d.well) - set(zone.index):
        raise ValueError(f"wells not in the registry: {sorted(set(d.well) - set(zone.index))}")
    d["zone"] = d.well.map(zone)
    return d.pivot_table(index="year", columns="zone", values="af", aggfunc="sum").reindex(columns=PLACES).fillna(0.0)


def others_share(tw: pd.DataFrame, years=SPLIT_YEARS) -> pd.Series:
    """Zone shares of municipal groundwater pumped by providers other than Tucson Water."""
    st = pd.read_csv(GENERATED / "stresses_1940_2010.csv", keep_default_na=False)
    m = st[(st.term == "pumping_municipal") & st.year.between(*years)].groupby("zone").af.sum().reindex(PLACES)
    o = m - tw.loc[years[0]:years[1]].sum()
    if o.isna().any() or (o < 0).any():
        raise ValueError(f"other providers' pumping invalid: {o.to_dict()}")
    return o / o.sum()


def corrected(full10: pd.DataFrame, tw: pd.DataFrame, split_years=SPLIT_YEARS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The tenth's inputs with municipal groundwater placed by the rule, and the yearly table of the change."""
    # full precision, as test_years_report builds it; the csv is rounded to the acre foot
    st = pd.read_csv(GENERATED / "stresses_2011_2024.csv", keep_default_na=False)
    old = st[st.term == "pumping_municipal"].pivot_table(index="year", columns="zone", values="af",
                                                         aggfunc="sum").reindex(columns=PLACES)
    total = a.sector_pumping(a.load_tucson(fetch.ama_supply_demand())).municipal
    sh = others_share(tw, split_years)
    out = full10.copy()
    out["af"] = out.af.astype(float)
    rows = []
    for y in range(TEST[0], TEST[1] + 1):
        rest = total[y] - tw.loc[y].sum()
        if rest < 0 or abs(old.loc[y].sum() - total[y]) > 3:
            raise ValueError(f"municipal totals do not fit in {y}")
        new = tw.loc[y] + rest * sh
        row = {"year": y, "ama_total": total[y], "tucson_water": tw.loc[y].sum()}
        for z in B.ZONES:
            m = (out.year == y) & (out.term == "pumping") & (out.zone == z)
            if m.sum() != 1:
                raise ValueError(f"expected one pumping row for {z} in {y}, found {m.sum()}")
            out.loc[m, "af"] += new[z] - old.loc[y, z]
            row |= {f"tw_{z}": tw.loc[y, z], f"old_{z}": old.loc[y, z], f"new_{z}": new[z]}
        rows.append(row)
    if (out[out.term == "pumping"].af < 0).any():
        raise ValueError("negative pumping")
    return out, pd.DataFrame(rows).set_index("year")


def main() -> dict:
    from pipeline import budget2 as b2, revision11_report as r11
    tw = by_zone()
    f = b2.fit()  # asserts the calibration equals two_zone_check's
    f10 = f["inputs10"]
    f12, t = corrected(f10, tw)
    res = {"10": r11.score(f, f10), "12": r11.score(f, f12),
           "12_others_2010": r11.score(f, corrected(f10, tw, (2010, 2010))[0])}
    rows = [{"revision": k, "zone": z, **r[z], "c1": r["c1"], "c2": r["c2"], "c4": r["c4"]}
            for k, r in res.items() for z in b2.ZONES]
    s = pd.DataFrame(rows)
    s.to_csv(GENERATED / "revision12_scores.csv", index=False, float_format="%.3f")
    t.to_csv(GENERATED / "revision12_pumping.csv", float_format="%.0f")
    adopt = bool(res["12"]["c2"] and res["12"]["c4"])
    mean = t.mean()
    o = "% Written by pipeline/revision12_report.py. Do not edit.\n"
    mac = lambda n, v: f"\\newcommand{{\\RevTwelve{n}}}{{{v}}}\n"  # noqa: E731
    o += mac("OldAvraShare", f"{100 * t.old_recharge.sum() / t.ama_total.sum():.0f}")
    o += mac("NewAvraShare", f"{100 * t.new_recharge.sum() / t.ama_total.sum():.0f}")
    for z in B.ZONES:
        o += mac(f"Old{z.capitalize()}", f"{mean[f'old_{z}']:,.0f}") + mac(f"New{z.capitalize()}", f"{mean[f'new_{z}']:,.0f}")
    for z in b2.ZONES:
        for tag, k in (("", "12"), ("Ten", "10")):
            o += mac(f"Total{tag}{z.capitalize()}", f"{res[k][z]['sim_total']:.1f}")
            o += mac(f"Rmse{tag}{z.capitalize()}", f"{res[k][z]['rmse']:.2f}")
        o += mac(f"Obs{z.capitalize()}", f"{res['12'][z]['obs_total']:.1f}")
        o += mac(f"Persist{z.capitalize()}", f"{res['12'][z]['persistence']:.2f}")
    (GENERATED / "revision12_numbers.tex").write_text(o)
    pd.set_option("display.width", 220)
    print(others_share(tw).round(3).to_dict())
    print(t.round(0).to_string())
    print(s.round(3).to_string())
    print("adopt" if adopt else "not adopted")
    return {"adopt": adopt, "scores": s, "pumping": t}


if __name__ == "__main__":
    main()
