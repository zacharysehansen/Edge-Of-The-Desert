"""Eighth budget revision: where the pumping was in the test years.

Run with  python -m pipeline.revision8_report  (after revision7_report).

RULE, fixed before the run (2026-12-11).

Why. Until now the test years' pumping is ADWR's yearly AMA total by sector,
split among the zones by each sector's 2006 to 2010 shares in ADWR's model.
Tucson Water moved recovery pumping toward its Avra Valley well fields after
2010, so the split is the likely cause of both misses left in the seventh
revision (Avra Valley rises too far, the river zone too little; publication,
"Limits of the stand in"). ADWR's pumping by well was requested on
2026-12-07 and has not arrived.

Data. AZ-Hydro (Majumdar and others 2026, Zenodo 10.5281/zenodo.19057935,
CC BY 4.0), annual groundwater pumping per ADWR subbasin, a machine learning
estimate trained on ADWR's well meter records 1984 to 2024. File
ADWR/Subbasin_Total_GW.csv, copied to data/raw/v5/azhydro/. Its volumes are
not used, since the totals jump by a factor of about 3.5 between 1989 and 1990
and count every 2 km cell that touches a subbasin; only the change in Avra
Valley's share of the two subbasins (Avra Valley and Upper Santa Cruz) is.
Before this rule was written its share was set beside the share of the
recharge zone in ADWR's model over 1985 to 2010 (correlation 0.87), and its
yearly share over 2011 to 2024 was seen; no water levels were run with it.

Change. For each test year y, with P(y) the pumping in the three zones as
now, r(y) the recharge zone's share of P(y) as now, a(y) AZ-Hydro's Avra
Valley share and a0 its mean over 2006 to 2010, the recharge zone pumps
(r(y) + a(y) - a0) P(y) and the urban and river zones share the rest in their
present ratio for that year. Pumping outside the zones and all other inputs
are unchanged. Calibration years are unchanged, so the parameters are the
seventh revision's (asserted).

Adoption. The eighth revision replaces the seventh as the stand in only if
all of these hold. (1) Its recharge zone total change over 2011 to 2024 is
closer to the measured total than the seventh's. (2) Its river zone total is
no further from the measured total than the seventh's. (3) Its urban yearly
error over the test years is no more than 10 percent above the seventh's.
(4) Criteria two and four of the held out test pass. Criteria one and three
are reported, not required.

After the run (second look, not part of the rule): the engine's baseline
moves all of the town's recovery pumping that the stresses place in the urban
and river zones into the recharge zone (amendment of 2026-12-09). The same
move is scored on the test years, to see whether the levels support it.

Writes publication/generated/revision8_numbers.tex and revision8_pumping.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import budget as B, budget_report as brep  # noqa: E402
from pipeline import revision4_report as r4, revision5_report as r5, revision7_report as r7  # noqa: E402
from pipeline import adwr_model as am, diagnosis_report as dr, validation_report as vr  # noqa: E402
from pipeline.paths import GENERATED, ROOT  # noqa: E402

AZH = ROOT / "data/raw/v5/azhydro/Subbasin_Total_GW.csv"
TOL = 1.10
TEST = (2011, 2024)


def avra_share() -> pd.Series:
    a = pd.read_csv(AZH)
    a = a[a.Subbasin.isin(["AVRA VALLEY", "UPPER SANTA CRUZ"])].pivot(index="Year", columns="Subbasin",
                                                                       values="Volume_AF")
    return a["AVRA VALLEY"] / a.sum(axis=1)


def moved_pumping(full: pd.DataFrame, share: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    a0 = share.loc[2006:2010].mean()
    out = full.copy()
    rows = []
    for y in range(TEST[0], TEST[1] + 1):
        m = (out.year == y) & (out.term == "pumping") & out.zone.isin(B.ZONES)
        p = out[m].set_index("zone").af
        tot = p.sum()
        r = p["recharge"] / tot
        r_new = r + share.loc[y] - a0
        rest = p[["urban", "river"]] / p[["urban", "river"]].sum() * (1 - r_new) * tot
        new = pd.Series({"recharge": r_new * tot, **rest.to_dict()})
        for z in B.ZONES:
            out.loc[m & (out.zone == z), "af"] = new[z]
        rows.append({"year": y, "share_before": r, "share_after": r_new,
                     "moved_af": new["recharge"] - p["recharge"], "total_af": tot})
    return out, pd.DataFrame(rows)


def all_recovery(full: pd.DataFrame) -> pd.DataFrame:
    """The test years with all urban and river recovery pumping moved to the recharge zone."""
    st = pd.read_csv(GENERATED / "stresses_2011_2024.csv")
    rec = st[st.term == "pumping_municipal_recovery"].pivot_table(index="year", columns="zone", values="af",
                                                                    aggfunc="sum").fillna(0.0)
    f = full.copy()
    pump = f.term == "pumping"
    for y in range(TEST[0], TEST[1] + 1):
        for z in ("urban", "river"):
            mv = rec.loc[y, z]
            f.loc[pump & (f.year == y) & (f.zone == z), "af"] -= mv
            f.loc[pump & (f.year == y) & (f.zone == "recharge"), "af"] += mv
    return f


def levels7() -> pd.DataFrame:
    x = r4.build()
    b = x["b"]
    zone = am.cell_zones()
    active = (am.load_model(r5.a4.fetch.adwr_tucson_model() / "tuc2010" / "Input").bas6.ibound.array
              > 0).any(axis=0)
    _, share, w = r5.bands(zone, active, dr.well_table()[0])
    urb = r5.weighted(w, share, "rise_ft").rename(columns={"value": "median_rise_ft"}).assign(zone="urban")
    riv = pd.read_csv(GENERATED / "levels_river_area_weighted.csv")[["zone", "year", "median_rise_ft", "flagged"]]
    lv = b["levels"]
    cols = ["zone", "year", "median_rise_ft", "flagged"]
    lv5 = pd.concat([lv[lv.zone != "urban"][cols], urb[cols]], ignore_index=True)
    return x, pd.concat([lv5[lv5.zone != "river"], riv], ignore_index=True)


def main() -> dict:
    x, lv7 = levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    cal = full[full.year <= B.CAL[1]]
    s = B.setup_from_inputs(cal, b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv7, sy0)
    want = json.loads((GENERATED / "budget_params_revised7.json").read_text())["fit"]["cost"]
    assert np.isclose(info7["cost"], want, rtol=1e-6), "calibration should equal the seventh revision's"

    sh = avra_share()
    full8, moved = moved_pumping(full, sh)
    m = sh.loc[1985:2010]
    st = pd.read_csv(GENERATED / "stresses_1940_2010.csv").fillna({"zone": ""})
    pz = st[st.term.str.startswith("pumping_") & st.zone.isin(B.ZONES)].groupby(["year", "zone"]).af.sum().unstack()
    corr = float(np.corrcoef(m.values, (pz["recharge"] / pz.sum(axis=1)).loc[1985:2010].values)[0, 1])

    R = {}
    for tag, f in (("7", full), ("8", full8), ("all", all_recovery(full))):
        run, res = vr.score(dict(s=s, p=p7, levels=lv7), f, grav, levels=lv7)
        R[tag] = dict(res=res, c1=res["c1"].set_index("zone"), c2=res["c2"].set_index("zone"))
    a, s7 = R["8"], R["7"]
    obs = a["c2"]["observed_total_ft"]
    gap = lambda d, z: abs(d["c2"].loc[z, "budget_total_ft"] - obs[z])  # noqa: E731
    ok = dict(recharge=gap(a, "recharge") < gap(s7, "recharge"),
              river=gap(a, "river") <= gap(s7, "river"),
              urban=a["c1"].loc["urban", "rmse_budget"] <= TOL * s7["c1"].loc["urban", "rmse_budget"],
              two_four=bool(a["res"]["ok2"] and a["res"]["ok4"]))
    adopt = all(ok.values())
    moved.to_csv(GENERATED / "revision8_pumping.csv", index=False, float_format="%.4f")

    def mac(n, v):
        return f"\\newcommand{{\\RevEight{n}}}{{{v}}}\n"

    pf = lambda v: "PASS" if v else "FAIL"  # noqa: E731
    o = "% Written by pipeline/revision8_report.py. Do not edit.\n"
    o += mac("Corr", f"{corr:.2f}")
    o += mac("ShareBefore", f"{100 * moved.share_before.mean():.0f}")
    o += mac("ShareAfter", f"{100 * moved.share_after.mean():.0f}")
    o += mac("AzBase", f"{100 * sh.loc[2006:2010].mean():.0f}")
    o += mac("AzTest", f"{100 * sh.loc[TEST[0]:TEST[1]].mean():.0f}")
    o += mac("Moved", f"{moved.moved_af.mean():,.0f}")
    for z in B.ZONES:
        t = z.capitalize()
        for tag, d in (("", a), ("Seven", s7)):
            o += mac(f"TestRmse{tag}{t}", f"{d['c1'].loc[z, 'rmse_budget']:.2f}")
            o += mac(f"TestSimTotal{tag}{t}", f"{d['c2'].loc[z, 'budget_total_ft']:+.1f}")
        o += mac(f"TestObsTotal{t}", f"{obs[z]:+.1f}")
        o += mac(f"TestRmsePersist{t}", f"{a['c1'].loc[z, 'rmse_persistence']:.2f}")
    for i in range(1, 5):
        o += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i - 1]}", pf(a["res"][f"ok{i}"]))
    o += mac("Grav", f"{a['res']['stat']:.1f}")
    for k, v in ok.items():
        o += mac(f"Ok{k.replace('_', '').capitalize()}", "yes" if v else "no")
    o += mac("Adopted", "replaces" if adopt else "does not replace")
    al = R["all"]
    for z in B.ZONES:
        t = z.capitalize()
        o += mac(f"AllTotal{t}", f"{al['c2'].loc[z, 'budget_total_ft']:+.1f}")
        o += mac(f"AllRmse{t}", f"{al['c1'].loc[z, 'rmse_budget']:.2f}")
    o += mac("AllGrav", f"{al['res']['stat']:.1f}")
    (GENERATED / "revision8_numbers.tex").write_text(o)

    pd.set_option("display.width", 200)
    print("AZ-Hydro share vs model recharge share 1985-2010, r =", round(corr, 2))
    print(moved.round(3).to_string())
    for tag in ("7", "8", "all"):
        print("revision", tag)
        print(R[tag]["c1"].round(2).to_string())
        print(R[tag]["c2"].round(2).to_string())
        print({k: R[tag]["res"][k] for k in ("ok1", "ok2", "ok3", "ok4", "stat")})
    print(ok, "adopt" if adopt else "not adopted")
    return dict(ok=ok, adopt=adopt, corr=corr, moved=moved, res=a["res"])


if __name__ == "__main__":
    main()
