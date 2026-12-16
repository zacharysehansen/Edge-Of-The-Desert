"""Tenth budget revision: ADWR's records of storage and recovery at CAVSARP and SAVSARP.

Run with  python -m pipeline.revision10_report  (after revision8_report).

RULE, fixed before the run (2026-12-16).

Why. The two CAP storage facilities in Avra Valley, CAVSARP and SAVSARP, are
the largest recharge and, through Tucson Water's Clearwater wells, among the
largest pumping in the recharge zone. In the test years both were estimates.
Recharge there was ADWR's AMA wide CAP storage times a zone share that for
2011 to 2014 runs in a straight line from the ADWR model's 2010 split to CAP's
2015 split (ticket 20 found the inputs 12,000 to 19,000 acre feet a year below
an upper bound in those years, which could not settle them). Recovery pumping
there was ADWR's AMA recovery total times the zone's 2006 to 2010 share in
ADWR's model (54 percent), checked against one year of Tucson Water's own
figures (2022). The eighth revision moves pumping toward Avra Valley by
AZ-Hydro's estimated subbasin shares.

Data. ADWR's records for public records request 120726Hansen, received
2026-12-16 (fetch.adwr_clearwater, read by recharge.clearwater_records): for
every water storage permit at the two facilities and year 2011 to 2024, CAP
water delivered, physical losses, annual recovery (water stored and recovered
in the same year), cut to the aquifer and long term credits recovered. Before
this rule was written the yearly totals were read and set beside the inputs:
delivered equals CAP's named deliveries in every year 2015 to 2024, and
Tucson Water's annual recovery in 2022 (70,588 acre feet) equals the
Clearwater recovery Tucson Water published (70,587). No water levels were run.

Change. Start from the seventh revision's inputs (the eighth's AZ-Hydro move
is dropped, since measured recovery replaces the estimate it stood for). For
each test year y:
(a) Recharge. The CAP part of the recharge zone's facility recharge (its
    facility recharge less its constructed effluent recharge) becomes ADWR's
    physical recharge at the two facilities, delivered less physical losses
    (the cut to the aquifer stays, as everywhere in the budget). The
    difference goes to the river zone's facility recharge, so the AMA's CAP
    storage is unchanged.
(b) Recovery. The recharge zone's recovery pumping becomes Tucson Water's
    annual recovery at the two facilities, which its Clearwater wells in Avra
    Valley pump. The difference is taken from (or given to) the urban and river
    zones' recovery pumping in their ratio that year, so the AMA's recovery
    pumping is unchanged. Recovery by other holders (0 to 4,000 acre feet a
    year) and Tucson Water's long term credits recovered (at most 4,809) are
    not placed by ADWR's records and keep the stresses' split.
Calibration years are unchanged, so the parameters are the seventh revision's
(asserted).

Adoption. The tenth revision replaces the eighth as the stand in if criteria
two and four of the held out test pass. Its fit to the test years is reported
beside the eighth's and is not required: the tenth's inputs are measured where
the eighth's are estimated, and choosing between inputs by their fit to the
test years would spend the test.

If adopted, the engine (engine_data_report) runs to 2024 on the tenth's
inputs and takes its 2020 to 2024 base terms from them. The amendment of
2026-12-09 that moved all recovery pumping to the recharge zone is withdrawn,
since ADWR's records place only Tucson Water's Clearwater recovery there, and
a change in the town's recovered CAP changes recovery pumping in each zone in
that zone's share of 2020 to 2024 recovery pumping in the tenth's inputs.

RESULT (2026-12-16): criteria two and four pass; the tenth revision replaces
the eighth. Recharge zone +27.9 ft over 2011 to 2024 (eighth +31.7, measured
+10.0), urban +10.2 (eighth +7.4, measured +5.0), river +9.2 (eighth +6.5,
measured +15.7). Nearly all of the change comes from recovery.

Reported, not part of the rule: (a) alone and (b) alone, to show which part
moves the levels.

Writes publication/generated/revision10_numbers.tex, revision10_inputs.csv
and revision10_clearwater.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import budget as B, fetch, recharge as rc, validation_report as vr  # noqa: E402
from pipeline import revision8_report as r8  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402

TEST = r8.TEST


def clearwater() -> pd.DataFrame:
    return rc.clearwater_annual(rc.clearwater_records(fetch.adwr_clearwater())).loc[TEST[0]:TEST[1]]


def corrected(full: pd.DataFrame, cw: pd.DataFrame, recharge=True, recovery=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = pd.read_csv(GENERATED / "stresses_2011_2024.csv", keep_default_na=False)
    eff = st[(st.term == "recharge_usf_effluent_constructed") & (st.zone == "recharge")].groupby("year").af.sum()
    rec = st[st.term == "pumping_municipal_recovery"].pivot_table(index="year", columns="zone", values="af",
                                                                  aggfunc="sum").fillna(0.0)
    out = full.copy()
    out["af"] = out.af.astype(float)
    rows = []
    for y in range(TEST[0], TEST[1] + 1):
        fac = (out.year == y) & (out.term == "recharge_facility")
        pmp = (out.year == y) & (out.term == "pumping")
        cap_in = out.loc[fac & (out.zone == "recharge"), "af"].sum() - eff.get(y, 0.0)
        d_rch = cw.loc[y, "physical"] - cap_in
        rec_in = rec.loc[y, "recharge"]
        d_pmp = cw.loc[y, "tw_annual_recovery"] - rec_in
        ur = rec.loc[y, ["urban", "river"]]
        if recharge:
            out.loc[fac & (out.zone == "recharge"), "af"] += d_rch
            out.loc[fac & (out.zone == "river"), "af"] -= d_rch
        if recovery:
            out.loc[pmp & (out.zone == "recharge"), "af"] += d_pmp
            for z in ("urban", "river"):
                out.loc[pmp & (out.zone == z), "af"] -= d_pmp * ur[z] / ur.sum()
        rows.append({"year": y, "cap_recharge_inputs_af": cap_in, "cap_recharge_adwr_af": cw.loc[y, "physical"],
                     "recharge_change_af": d_rch, "recovery_inputs_af": rec_in,
                     "recovery_adwr_af": cw.loc[y, "tw_annual_recovery"], "recovery_change_af": d_pmp,
                     "recovery_urban_river_af": ur.sum()})
    t = pd.DataFrame(rows).set_index("year")
    assert (t.recovery_urban_river_af - t.recovery_change_af >= 0).all(), "urban and river recovery below zero"
    for term in ("recharge_facility", "pumping"):
        assert (out[out.term == term].af >= -1e-6).all(), f"negative {term}"
    return out, t


def main() -> dict:
    x, lv7 = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv7, sy0)
    want = json.loads((GENERATED / "budget_params_revised7.json").read_text())["fit"]["cost"]
    assert np.isclose(info7["cost"], want, rtol=1e-6), "calibration should equal the seventh revision's"

    cw = clearwater()
    full10, change = corrected(full, cw)
    variants = {"7": full, "8": r8.moved_pumping(full, r8.avra_share())[0], "10": full10,
                "recharge_only": corrected(full, cw, recovery=False)[0],
                "recovery_only": corrected(full, cw, recharge=False)[0]}
    R = {}
    for tag, f in variants.items():
        run, res = vr.score(dict(s=s, p=p7, levels=lv7), f, grav, levels=lv7)
        R[tag] = dict(res=res, c1=res["c1"].set_index("zone"), c2=res["c2"].set_index("zone"))
    a = R["10"]
    adopt = bool(a["res"]["ok2"] and a["res"]["ok4"])

    cw.to_csv(GENERATED / "revision10_clearwater.csv", float_format="%.0f")
    change.to_csv(GENERATED / "revision10_inputs.csv", float_format="%.0f")

    def mac(n, v):
        return f"\\newcommand{{\\RevTen{n}}}{{{v}}}\n"

    pf = lambda v: "PASS" if v else "FAIL"  # noqa: E731
    k = lambda v: f"{v:,.0f}"  # noqa: E731
    o = "% Written by pipeline/revision10_report.py. Do not edit.\n"
    early, late = change.loc[2011:2014], change.loc[2015:2024]
    o += mac("RechargeChangeEarlyMin", k(-early.recharge_change_af.max()))
    o += mac("RechargeChangeEarlyMax", k(-early.recharge_change_af.min()))
    o += mac("RechargeChangeLateMax", k(late.recharge_change_af.abs().max()))
    o += mac("RechargeChangeMean", k(change.recharge_change_af.mean()))
    o += mac("RecoveryAdwrMean", k(change.recovery_adwr_af.mean()))
    o += mac("RecoveryInputsMean", k(change.recovery_inputs_af.mean()))
    o += mac("RecoveryChangeMean", k(change.recovery_change_af.mean()))
    o += mac("RecoveryChangeMax", k(change.recovery_change_af.max()))
    o += mac("RecoveryChangeMin", k(change.recovery_change_af.min()))
    o += mac("RecoveryAdwrFirst", k(change.recovery_adwr_af.iloc[0]))
    o += mac("RecoveryAdwrLast", k(change.recovery_adwr_af.iloc[-1]))
    o += mac("RecoveryAdwrTwentyTwentyTwo", k(cw.loc[2022, "tw_annual_recovery"]))
    o += mac("OtherRecoveryMax", k((cw.annual_recovery - cw.tw_annual_recovery).max()))
    o += mac("TwLtsMax", k(cw.tw_lts_recovery.max()))
    obs = a["c2"]["observed_total_ft"]
    names = {"": "10", "Eight": "8", "Seven": "7", "RechargeOnly": "recharge_only", "RecoveryOnly": "recovery_only"}
    for z in B.ZONES:
        t = z.capitalize()
        o += mac(f"TestObsTotal{t}", f"{obs[z]:+.1f}")
        o += mac(f"TestRmsePersist{t}", f"{a['c1'].loc[z, 'rmse_persistence']:.2f}")
        for tag, key in names.items():
            o += mac(f"TestRmse{tag}{t}", f"{R[key]['c1'].loc[z, 'rmse_budget']:.2f}")
            o += mac(f"TestSimTotal{tag}{t}", f"{R[key]['c2'].loc[z, 'budget_total_ft']:+.1f}")
    for tag, key in names.items():
        for i in range(1, 5):
            o += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i - 1]}{tag}", pf(R[key]["res"][f"ok{i}"]))
        o += mac(f"Grav{tag}", f"{R[key]['res']['stat']:.1f}")
    over = lambda key: R[key]["c2"].loc["recharge", "budget_total_ft"] - obs["recharge"]  # noqa: E731
    o += mac("OvershootSeven", f"{over('7'):.0f}")
    o += mac("OvershootTen", f"{over('10'):.0f}")
    o += mac("Adopted", "replaces" if adopt else "does not replace")
    (GENERATED / "revision10_numbers.tex").write_text(o)

    pd.set_option("display.width", 200)
    print(change.round(0).to_string())
    for tag in variants:
        print("revision", tag)
        print(R[tag]["c1"].round(2).to_string())
        print(R[tag]["c2"].round(2).to_string())
        print({q: R[tag]["res"][q] for q in ("ok1", "ok2", "ok3", "ok4", "stat")})
    print("adopt" if adopt else "not adopted")
    return dict(adopt=adopt, change=change, R=R, full10=full10)


if __name__ == "__main__":
    main()
