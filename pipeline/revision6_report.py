"""Sixth budget revision: the urban to river flow response held at ADWR's transmissivity.

Run with  python -m pipeline.revision6_report  (after revision5_report).
Fixed before fitting in the publication (results, "Sixth revision", commit
67df25a). Built after the test.

- As the fifth revision (revision 4 inputs, area weighted urban series, median
  well elsewhere), with k_urban_river held at the value computed from ADWR's
  transmissivity as in the first revision; the other eleven parameters are
  calibrated on 1985 to 2010.
- Scored like the fifth. Replaces it as the stand in only if: the river zone's
  2011 to 2024 total is closer to the measured total; the urban test error
  against the area weighted series is no more than 10 percent above the
  fifth's; criteria two and four pass; calibration error in each zone is no
  more than 10 percent above the fifth's.

Writes publication/generated/revision6_levels.csv, revision6_benchmark.csv,
budget_params_revised6.json and revision6_numbers.tex, and
publication/figures/revision6_levels.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import benchmark_report as br_, budget as B, budget_report as brep  # noqa: E402
from pipeline import revision4_report as r4, validation as V, validation_report as vr  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TOL = 1.10
LINK = "k_urban_river"
TEXT, TEXT2 = "#191919", "#666666"
C_OBS, C_R5, C_R6 = "#191919", "#f47230", "#257de0"
LABELS = {"recharge": "Recharge zone (Avra Valley)", "urban": "Urban zone (weighted by area)",
          "river": "River zone"}


def flows(s, p, full):
    run = V.simulate(s, p, full)
    t = run["years"] >= V.TEST[0]
    c = run["years"] <= B.CAL[1]
    i = B.LINKS.index(("urban", "river"))
    return run, float(run["Q"][t, i].mean()), float(run["Q"][(run["years"] >= B.CAL[0]) & c, i].mean())


def main():
    x = r4.build()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    k_phys = float(b["k_fixed"][B.LINKS.index(("urban", "river"))])
    from pipeline import adwr_model as am, diagnosis_report as dr, revision5_report as r5
    zone = am.cell_zones()
    active = (am.load_model(r5.a4.fetch.adwr_tucson_model() / "tuc2010" / "Input").bas6.ibound.array
              > 0).any(axis=0)
    _, share, w = r5.bands(zone, active, dr.well_table()[0])
    urb = r5.weighted(w, share, "rise_ft").rename(columns={"value": "median_rise_ft"}).assign(zone="urban")
    lv = b["levels"]
    lv5 = pd.concat([lv[lv.zone != "urban"], urb[["zone", "year", "median_rise_ft", "n_wells",
                                                  "flagged"]]], ignore_index=True)
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], b["flows"], b["zh"],
                            b["sy"], b["weights"])
    p5, info5 = B.calibrate(s, lv5, sy0)
    want5 = json.loads((GENERATED / "budget_params_revised5.json").read_text())["fit"]["cost"]
    assert np.isclose(info5["cost"], want5, rtol=1e-6), "fifth revision should refit identically"
    p6, info6 = B.calibrate(s, lv5, sy0, hold={LINK: k_phys})

    out_rows = {}
    for tag, p in (("5", p5), ("6", p6)):
        run, res = vr.score(dict(s=s, p=p, levels=lv5), full, grav, levels=lv5)
        fit, _ = brep.fit_stats(s, p, lv5)
        _, q_test, q_cal = flows(s, p, full)
        out_rows[tag] = dict(run=run, res=res, fit=fit.set_index("zone"), q_test=q_test, q_cal=q_cal)
    r5, r6 = out_rows["5"], out_rows["6"]
    c2_5, c2_6 = r5["res"]["c2"].set_index("zone"), r6["res"]["c2"].set_index("zone")
    c1_5, c1_6 = r5["res"]["c1"].set_index("zone"), r6["res"]["c1"].set_index("zone")
    obs_river = c2_6.loc["river", "observed_total_ft"]
    closer = abs(c2_6.loc["river", "budget_total_ft"] - obs_river) < \
        abs(c2_5.loc["river", "budget_total_ft"] - obs_river)
    urban_ok = c1_6.loc["urban", "rmse_budget"] <= TOL * c1_5.loc["urban", "rmse_budget"]
    cal_ok = all(r6["fit"].loc[z, "rmse"] <= TOL * r5["fit"].loc[z, "rmse"] for z in B.ZONES)
    adopt = bool(closer and urban_ok and r6["res"]["ok2"] and r6["res"]["ok4"] and cal_ok)

    lt = vr.levels_table(s, r6["run"], lv5)
    bench, f = br_.compare(lt, r6["res"]["c3"], r6["res"]["c4"], prefix="adwr_revised5")
    lt.to_csv(GENERATED / "revision6_levels.csv", index=False, float_format="%.3f")
    bench.to_csv(GENERATED / "revision6_benchmark.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_params_revised6.json").write_text(
        json.dumps(brep.params_json(dict(b, s=s, eff_fit=x["fit"]), info6) | {"held": {LINK: k_phys}},
                   indent=1))
    figure(s, lv5, r5["run"], r6["run"], FIGURES / "revision6_levels.pdf")

    def mac(n, v):
        return f"\\newcommand{{\\RevSix{n}}}{{{v}}}\n"

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    names = B.names()
    o = "% Written by pipeline/revision6_report.py. Do not edit.\n"
    o += mac("K", f"{k_phys:,.0f}")
    o += mac("KFive", f"{info5['x'][names.index(LINK)]:,.0f}")
    o += mac("Cost", f"{info6['cost']:.2f}")
    o += mac("CostFive", f"{info5['cost']:.2f}")
    o += mac("OnBound", int(sum(np.isclose(v, lo) or np.isclose(v, hi) for n, v, lo, hi in
                                zip(names, info6["x"], info6["lo"], info6["hi"]) if n != LINK)))
    for i, z in enumerate(B.ZONES):
        t = z.capitalize()
        o += mac(f"Sy{t}", f"{info6['x'][i]:.2f}")
        o += mac(f"N{t}", f"{info6['x'][names.index('n_' + z)]:,.0f}")
        o += mac(f"NFive{t}", f"{info5['x'][names.index('n_' + z)]:,.0f}")
        o += mac(f"CalRmse{t}", f"{r6['fit'].loc[z, 'rmse']:.2f}")
        o += mac(f"CalRmseFive{t}", f"{r5['fit'].loc[z, 'rmse']:.2f}")
        o += mac(f"CalSim{t}", f"{r6['fit'].loc[z, 'sim_total']:+.1f}")
        o += mac(f"CalObs{t}", f"{r6['fit'].loc[z, 'obs_total']:+.1f}")
        o += mac(f"TestRmse{t}", f"{c1_6.loc[z, 'rmse_budget']:.2f}")
        o += mac(f"TestRmseFive{t}", f"{c1_5.loc[z, 'rmse_budget']:.2f}")
        o += mac(f"TestRmsePersist{t}", f"{c1_6.loc[z, 'rmse_persistence']:.2f}")
        o += mac(f"TestR{t}", f"{c1_6.loc[z, 'r']:.2f}")
        o += mac(f"TestSimTotal{t}", f"{c2_6.loc[z, 'budget_total_ft']:+.1f}")
        o += mac(f"TestSimTotalFive{t}", f"{c2_5.loc[z, 'budget_total_ft']:+.1f}")
        o += mac(f"TestObsTotal{t}", f"{c2_6.loc[z, 'observed_total_ft']:+.1f}")
        r = bench.set_index("zone").loc[z]
        o += mac(f"Bench{t}Ratio", f"{100 * (r.ratio - 1):+.0f}")
    o += mac("FlowTest", f"{r6['q_test']:,.0f}")
    o += mac("FlowTestFive", f"{r5['q_test']:,.0f}")
    o += mac("FlowCal", f"{r6['q_cal']:,.0f}")
    for i in range(1, 5):
        o += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i - 1]}", pf(r6["res"][f"ok{i}"]))
    o += mac("Grav", f"{r6['res']['stat']:.1f}")
    o += mac("GravFive", f"{r5['res']['stat']:.1f}")
    o += mac("LeverCorrect", int(r6["res"]["c4"].correct.sum()))
    o += mac("LeverRuns", len(r6["res"]["c4"]))
    o += mac("Closer", "yes" if closer else "no")
    o += mac("UrbanOk", "yes" if urban_ok else "no")
    o += mac("CalOk", "yes" if cal_ok else "no")
    o += mac("Adopted", "replaces" if adopt else "does not replace")
    (GENERATED / "revision6_numbers.tex").write_text(o)

    pd.set_option("display.width", 200)
    for tag in ("5", "6"):
        print("revision", tag)
        print(out_rows[tag]["fit"].round(2).to_string())
        print(out_rows[tag]["res"]["c1"].round(2).to_string())
        print(out_rows[tag]["res"]["c2"].round(2).to_string())
    print(dict(zip(names, np.round(info6["x"], 3))))
    print(bench.round(2).to_string())
    print(dict(closer=closer, urban_ok=urban_ok, cal_ok=cal_ok, adopt=adopt))
    print(o)


def figure(s, levels, run5, run6, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    yrs = range(B.CAL[0], V.TEST[1] + 1)
    obs = V._observed(levels)
    for ax, z in zip(axes, B.ZONES):
        i = B.ZONES.index(z)
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        ax.plot(yrs, obs[z].reindex(yrs).fillna(0).cumsum(), color=C_OBS, lw=2, label="Measured")
        for run, col, ls, lab in ((run5, C_R5, (0, (4, 2)), "Fifth revision"),
                                  (run6, C_R6, "-", "Sixth revision")):
            sim = pd.Series(B.observed_equivalent(s, run["dH"])[:, i], index=run["years"]).reindex(yrs)
            ax.plot(yrs, sim.cumsum(), color=col, lw=2, ls=ls, label=lab)
        ax.set_title(LABELS[z], fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("Water level change since 1984 (ft)", color=TEXT, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
