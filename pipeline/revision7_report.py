"""Seventh budget revision: the river target weighted by area.

Run with  python -m pipeline.revision7_report  (after river_wells_report and
revision5_report). Fixed before fitting in the publication (results,
"Seventh revision", commit 55168ea). Built after the test.

- As the fifth revision, with the river zone's series replaced by the reaches
  weighted by area (levels_river_area_weighted.csv from river_wells_report).
- Twelve parameters calibrated on 1985 to 2010, scored like the fifth with the
  river zone's criteria one and two against the new series.
- Replaces the fifth only if: river calibration error against the new series
  is lower than the fifth's on the same series; the river 2011 to 2024 total is
  no further from the new series' total than the fifth's; urban test error is
  within 10 percent of the fifth's; recharge calibration error is within 10
  percent of the fifth's; criteria two and four pass.

No output of ADWR's model is used: the steady part of each flow is zero
(December 9, 2026); the fifth revision is refit both ways for comparison.

Writes publication/generated/revision7_levels.csv, revision7_benchmark.csv,
budget_params_revised7.json and revision7_numbers.tex, and
publication/figures/revision7_levels.pdf.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import adwr_model as am, benchmark_report as br_, budget as B  # noqa: E402
from pipeline import budget_report as brep, diagnosis_report as dr  # noqa: E402
from pipeline import revision4_report as r4, revision5_report as r5, revision6_report as r6  # noqa: E402
from pipeline import validation_report as vr  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TOL = 1.10


def main():
    x = r4.build()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    zone = am.cell_zones()
    active = (am.load_model(r5.a4.fetch.adwr_tucson_model() / "tuc2010" / "Input").bas6.ibound.array
              > 0).any(axis=0)
    _, share, w = r5.bands(zone, active, dr.well_table()[0])
    urb = r5.weighted(w, share, "rise_ft").rename(columns={"value": "median_rise_ft"}).assign(zone="urban")
    riv = pd.read_csv(GENERATED / "levels_river_area_weighted.csv")
    riv = riv[["zone", "year", "median_rise_ft", "flagged"]]
    lv = b["levels"]
    cols = ["zone", "year", "median_rise_ft", "flagged"]
    lv5 = pd.concat([lv[lv.zone != "urban"][cols], urb[cols]], ignore_index=True)
    lv7 = pd.concat([lv5[lv5.zone != "river"], riv], ignore_index=True)

    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    cal = full[full.year <= B.CAL[1]]
    # the fifth revision as published, with steady flows from ADWR's model
    s5 = B.setup_from_inputs(cal, b["area_km2"], b["flows"], b["zh"], b["sy"], b["weights"])
    p5, info5 = B.calibrate(s5, lv5, sy0)
    want5 = json.loads((GENERATED / "budget_params_revised5.json").read_text())["fit"]["cost"]
    assert np.isclose(info5["cost"], want5, rtol=1e-6), "fifth revision should refit identically"
    # from the seventh revision on no output of ADWR's model is used
    s = B.setup_from_inputs(cal, b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv7, sy0)
    # the fifth revision in the same form, for constants and flows only
    p5z, info5z = B.calibrate(s, lv5, sy0)
    assert np.isclose(info5z["cost"], info5["cost"], rtol=1e-4), "steady flows should not matter"

    # both scored against the new targets (lv7) for the rule, and the fifth also
    # against its own targets for the record
    R = {}
    for tag, p, ss, pz in (("5", p5, s5, p5z), ("7", p7, s, p7)):
        run, res = vr.score(dict(s=ss, p=p, levels=lv7), full, grav, levels=lv7)
        fit, _ = brep.fit_stats(ss, p, lv7)
        _, q_test, q_cal = r6.flows(s, pz, full)
        R[tag] = dict(run=run, res=res, fit=fit.set_index("zone"), q_test=q_test, q_cal=q_cal,
                      c1=res["c1"].set_index("zone"), c2=res["c2"].set_index("zone"))
    a, f5 = R["7"], R["5"]
    obs_r = a["c2"].loc["river", "observed_total_ft"]
    cal_river = a["fit"].loc["river", "rmse"] < f5["fit"].loc["river", "rmse"]
    river_test = abs(a["c2"].loc["river", "budget_total_ft"] - obs_r) <= \
        abs(f5["c2"].loc["river", "budget_total_ft"] - obs_r)
    urban_ok = a["c1"].loc["urban", "rmse_budget"] <= TOL * f5["c1"].loc["urban", "rmse_budget"]
    rech_ok = a["fit"].loc["recharge", "rmse"] <= TOL * f5["fit"].loc["recharge", "rmse"]
    adopt = bool(cal_river and river_test and urban_ok and rech_ok and a["res"]["ok2"] and a["res"]["ok4"])

    lt = vr.levels_table(s, a["run"], lv7)
    bench, _ = br_.compare(lt, a["res"]["c3"], a["res"]["c4"], prefix="adwr_revised5")
    lt.to_csv(GENERATED / "revision7_levels.csv", index=False, float_format="%.3f")
    bench.to_csv(GENERATED / "revision7_benchmark.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_params_revised7.json").write_text(
        json.dumps(brep.params_json(dict(b, s=s, eff_fit=x["fit"]), info7), indent=1))
    r6.figure(s, lv7, f5["run"], a["run"], FIGURES / "revision7_levels.pdf")

    def mac(n, v):
        return f"\\newcommand{{\\RevSeven{n}}}{{{v}}}\n"

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    names = B.names()
    o = "% Written by pipeline/revision7_report.py. Do not edit.\n"
    o += mac("Cost", f"{info7['cost']:.2f}")
    o += mac("NMax", f"{B.N_MAX:,.0f}")
    o += mac("K", f"{info7['x'][names.index('k_urban_river')]:,.0f}")
    o += mac("KFive", f"{info5z['x'][names.index('k_urban_river')]:,.0f}")
    o += mac("OnBound", int(sum(np.isclose(v, lo) or np.isclose(v, hi)
                                for v, lo, hi in zip(info7["x"], info7["lo"], info7["hi"]))))
    for i, z in enumerate(B.ZONES):
        t = z.capitalize()
        o += mac(f"Sy{t}", f"{info7['x'][i]:.2f}")
        o += mac(f"SyFive{t}", f"{info5['x'][i]:.2f}")
        o += mac(f"N{t}", f"{info7['x'][names.index('n_' + z)]:,.0f}")
        o += mac(f"NFive{t}", f"{info5z['x'][names.index('n_' + z)]:,.0f}")
        for tag, d in (("", a), ("Five", f5)):
            o += mac(f"CalRmse{tag}{t}", f"{d['fit'].loc[z, 'rmse']:.2f}")
            o += mac(f"CalSim{tag}{t}", f"{d['fit'].loc[z, 'sim_total']:+.1f}")
            o += mac(f"TestRmse{tag}{t}", f"{d['c1'].loc[z, 'rmse_budget']:.2f}")
            o += mac(f"TestSimTotal{tag}{t}", f"{d['c2'].loc[z, 'budget_total_ft']:+.1f}")
        o += mac(f"CalObs{t}", f"{a['fit'].loc[z, 'obs_total']:+.1f}")
        o += mac(f"TestObsTotal{t}", f"{a['c2'].loc[z, 'observed_total_ft']:+.1f}")
        o += mac(f"TestRmsePersist{t}", f"{a['c1'].loc[z, 'rmse_persistence']:.2f}")
        o += mac(f"TestR{t}", f"{a['c1'].loc[z, 'r']:.2f}")
        o += mac(f"Bench{t}Ratio", f"{100 * (bench.set_index('zone').loc[z].ratio - 1):+.0f}")
    o += mac("FlowTest", f"{a['q_test']:,.0f}")
    o += mac("FlowTestFive", f"{f5['q_test']:,.0f}")
    o += mac("FlowCal", f"{a['q_cal']:,.0f}")
    o += mac("FlowCalFive", f"{f5['q_cal']:,.0f}")
    for i in range(1, 5):
        o += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i - 1]}", pf(a["res"][f"ok{i}"]))
    o += mac("Grav", f"{a['res']['stat']:.1f}")
    o += mac("LeverCorrect", int(a["res"]["c4"].correct.sum()))
    o += mac("LeverRuns", len(a["res"]["c4"]))
    for k, v in (("CalRiverOk", cal_river), ("RiverTestOk", river_test), ("UrbanOk", urban_ok),
                 ("RechargeOk", rech_ok)):
        o += mac(k, "yes" if v else "no")
    o += mac("Adopted", "replaces" if adopt else "does not replace")
    (GENERATED / "revision7_numbers.tex").write_text(o)

    pd.set_option("display.width", 200)
    for tag in ("5", "7"):
        print("revision", tag, "(scored on lv7)")
        print(R[tag]["fit"].round(2).to_string())
        print(R[tag]["c1"].round(2).to_string())
        print(R[tag]["c2"].round(2).to_string())
    print(dict(zip(names, np.round(info7["x"], 3))))
    print(bench.round(2).to_string())
    print(dict(cal_river=cal_river, river_test=river_test, urban_ok=urban_ok, rech_ok=rech_ok, adopt=adopt))
    print(o)


if __name__ == "__main__":
    main()
