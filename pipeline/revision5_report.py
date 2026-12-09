"""Fifth budget revision: the urban target weighted by area.

Run with  python -m pipeline.revision5_report  (after revision4_report,
adwr_revision4_report and urban_wells_report). Fixed before fitting in the
publication (results, "Fifth revision with an urban target weighted by area",
commit 9e06709). Built after the test.

- Urban wells inside the active area, banded by distance to the central well
  field with the edges of urban_wells_report, the two inner bands merged
  (0 to 1.1, 1.1 to 1.8, 1.8 mi or more). Each year's urban change is the band
  medians weighted by each band's share of the zone's active cells. A year
  counts only if every band has at least MIN_BAND_WELLS wells.
- Recharge and river zones keep the median well series.
- Revision 4's inputs; the twelve parameters calibrated on 1985 to 2010.
- Scored on 2011 to 2024 with the four criteria (urban criteria one and two
  against the new series); urban error against the median well as a diagnostic.
- Benchmark: ADWR's model without the double count, weighted the same way at
  the same well years.
- Adoption rule: urban test error against the new series below revision 4's
  against the same series; criteria two and four pass; recharge and river
  calibration RMSE no more than 10 percent above revision 4's.

Writes publication/generated/levels_urban_area_weighted.csv, revision5_levels.csv,
revision5_benchmark.csv, budget_params_revised5.json, adwr_revised5_*.csv and
revision5_numbers.tex, and publication/figures/revision5_urban.pdf.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import adwr_model as am, adwr_model_report as amr  # noqa: E402
from pipeline import adwr_revision4_report as a4, benchmark_report as br_  # noqa: E402
from pipeline import budget as B, budget_report as brep, diagnosis_report as dr  # noqa: E402
from pipeline import revision4_report as r4, urban_wells_report as uw  # noqa: E402
from pipeline import validation as V, validation_report as vr  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

MIN_BAND_WELLS = 3
CAL_TOL = 1.10
TEXT, TEXT2 = "#191919", "#666666"
C_MED, C_AREA, C_R4, C_R5 = "#9a9a9a", "#191919", "#f47230", "#257de0"


def bands(zone, active, ch) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Band edges (miles, inner two merged), each band's share of the urban
    zone's active cells, and the urban in grid well changes with a band."""
    mi = uw.miles_to(uw.field_cells(zone))
    w = ch[ch.in_grid & (ch.zone == "urban")].copy()
    w["mi"] = mi[w.row, w.col]
    sites = w[w.year.between(*V.TEST)].groupby("site").mi.first()
    q = np.quantile(sites.values, [0.5, 0.75])
    edges = np.array([-1e-9, q[0], q[1], np.inf])
    w["band"] = pd.cut(w.mi, edges, right=False, labels=False)
    uz = (zone == "urban") & active
    cells = np.array([(uz & (mi >= lo) & (mi < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])])
    return edges, cells / cells.sum(), w


def weighted(w: pd.DataFrame, share: np.ndarray, col: str) -> pd.DataFrame:
    g = w.groupby(["year", "band"])[col].agg(["median", "size"]).unstack("band")
    ok = (g["size"].reindex(columns=range(len(share))).fillna(0) >= MIN_BAND_WELLS).all(axis=1)
    v = (g["median"].reindex(columns=range(len(share))) * share).sum(axis=1)
    return pd.DataFrame({"year": g.index, "value": v.values, "n_wells": g["size"].sum(axis=1).values,
                         "flagged": ~ok.values})


def main():
    x = r4.build()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    src, m, zone, base, ti, _ = a4.setup()
    active = (m.bas6.ibound.array > 0).any(axis=0)
    ch, _ = dr.well_table()
    edges, share, w = bands(zone, active, ch)
    urb = weighted(w, share, "rise_ft").rename(columns={"value": "median_rise_ft"}).assign(zone="urban")
    levels = b["levels"]
    lv5 = pd.concat([levels[levels.zone != "urban"],
                     urb[["zone", "year", "median_rise_ft", "n_wells", "flagged"]]], ignore_index=True)

    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], b["flows"], b["zh"],
                            b["sy"], b["weights"])
    p, info = B.calibrate(s, lv5, sy0)
    run, res = vr.score(dict(s=s, p=p, levels=lv5), full, grav, levels=lv5)
    lt = vr.levels_table(s, run, lv5)
    fit5, _ = brep.fit_stats(s, p, lv5)
    p4, info4 = B.calibrate(s, levels, sy0)  # revision 4, as fitted in revision4_report
    assert np.isclose(info4["cost"], float(
        json.loads((GENERATED / "budget_params_revised4.json").read_text())["fit"]["cost"]), rtol=1e-6)
    fit4, _ = brep.fit_stats(s, p4, levels)
    run4 = V.simulate(s, p4, full)

    def urban_rmse(run_, target, years=V.TEST):
        sim = pd.Series(B.observed_equivalent(s, run_["dH"])[:, B.ZONES.index("urban")],
                        index=run_["years"])
        t = target[(target.zone == "urban") & ~target.flagged
                   & target.year.between(*years)].set_index("year").median_rise_ft
        e = sim.loc[t.index].values - t.values
        return float(np.sqrt(np.mean(e ** 2))), float(sim.loc[t.index].sum()), float(t.sum())

    u5_new, u5_tot, obs_new_tot = urban_rmse(run, lv5)
    u4_new, u4_tot, _ = urban_rmse(run4, lv5)
    u5_med, _, obs_med_tot = urban_rmse(run, levels)
    u4_med, _, _ = urban_rmse(run4, levels)
    f4, f5 = fit4.set_index("zone"), fit5.set_index("zone")
    cal_ok = all(f5.loc[z, "rmse"] <= CAL_TOL * f4.loc[z, "rmse"] for z in ("recharge", "river"))
    adopt = (u5_new < u4_new) and res["ok2"] and res["ok4"] and cal_ok

    # ADWR's model without the double count, urban weighted the same way
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "run"
        ws.mkdir()
        _, _, _, tw = a4._one((src, None, ws))
    wc = amr.well_changes(tw, ch)
    wcu = wc[wc.in_grid & (wc.zone == "urban")].copy()
    wcu["band"] = pd.cut(uw.miles_to(uw.field_cells(zone))[wcu.row, wcu.col], edges,
                         right=False, labels=False)
    ao = weighted(wcu, share, "rise_ft").set_index("year")
    asim = weighted(wcu, share, "sim_ft").set_index("year")
    a4lv = pd.read_csv(GENERATED / "adwr_revised4_levels.csv")
    keep = ~ao.flagged
    urb_a = pd.DataFrame({"zone": "urban", "year": ao.index[keep],
                          "observed_ft": ao.value[keep].values,
                          "simulated_ft": asim.value[keep].values,
                          "n_wells": ao.n_wells[keep].values})
    a5lv = pd.concat([a4lv[a4lv.zone != "urban"], urb_a], ignore_index=True)
    a5lv.to_csv(GENERATED / "adwr_revised5_levels.csv", index=False, float_format="%.3f")
    for k in ("gravity", "levers"):
        shutil.copyfile(GENERATED / f"adwr_revised4_{k}.csv", GENERATED / f"adwr_revised5_{k}.csv")
    lv, f = br_.compare(lt, res["c3"], res["c4"], prefix="adwr_revised5")

    urb.to_csv(GENERATED / "levels_urban_area_weighted.csv", index=False, float_format="%.3f")
    lt.to_csv(GENERATED / "revision5_levels.csv", index=False, float_format="%.3f")
    lv.to_csv(GENERATED / "revision5_benchmark.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_params_revised5.json").write_text(
        json.dumps(brep.params_json(dict(b, s=s, eff_fit=x["fit"]), info), indent=1))
    figure(levels, urb, run, run4, s, FIGURES / "revision5_urban.pdf")

    def mac(n, v):
        return f"\\newcommand{{\\RevFive{n}}}{{{v}}}\n"

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    out = "% Written by pipeline/revision5_report.py. Do not edit.\n"
    out += mac("EdgeOne", f"{edges[1]:.1f}")
    out += mac("EdgeTwo", f"{edges[2]:.1f}")
    for i, t in enumerate(("Inner", "Middle", "Outer")):
        out += mac(f"Share{t}", f"{100 * share[i]:.0f}")
    out += mac("FlaggedYears", int(urb[urb.year.between(B.CAL[0], V.TEST[1])].flagged.sum()))
    cal_med = levels[(levels.zone == "urban") & levels.year.between(*B.CAL)].median_rise_ft.sum()
    out += mac("CalObsUrbanMedian", f"{cal_med:+.1f}")
    out += mac("TestObsUrban", f"{obs_new_tot:+.1f}")
    out += mac("TestObsUrbanMedian", f"{obs_med_tot:+.1f}")
    out += mac("Cost", f"{info['cost']:.2f}")
    on_bound = sum(np.isclose(v, lo) or np.isclose(v, hi)
                   for v, lo, hi in zip(info["x"], info["lo"], info["hi"]))
    out += mac("OnBound", int(on_bound))
    names = B.names()
    for i, z in enumerate(B.ZONES):
        t = z.capitalize()
        out += mac(f"Sy{t}", f"{info['x'][i]:.2f}")
        out += mac(f"CalRmse{t}", f"{f5.loc[z, 'rmse']:.2f}")
        out += mac(f"CalRmseFour{t}", f"{f4.loc[z, 'rmse']:.2f}")
        out += mac(f"CalR{t}", f"{f5.loc[z, 'r']:.2f}")
        out += mac(f"CalSim{t}", f"{f5.loc[z, 'sim_total']:+.1f}")
        out += mac(f"CalObs{t}", f"{f5.loc[z, 'obs_total']:+.1f}")
    out += mac("KUrbanRiver", f"{info['x'][names.index('k_urban_river')]:,.0f}")
    out += mac("NUrban", f"{info['x'][names.index('n_urban')]:,.0f}")
    out += mac("NUrbanFour", f"{info4['x'][names.index('n_urban')]:,.0f}")
    out += mac("NRiver", f"{info['x'][names.index('n_river')]:,.0f}")
    out += mac("NRiverFour", f"{info4['x'][names.index('n_river')]:,.0f}")
    nsum = lambda i: i["x"][names.index("n_urban")] + i["x"][names.index("n_river")]  # noqa: E731
    out += mac("NSum", f"{nsum(info):,.0f}")
    out += mac("NSumFour", f"{nsum(info4):,.0f}")
    out += mac("SyRiverFour", f"{info4['x'][names.index('sy_river')]:.2f}")
    out += mac("SyUrbanFour", f"{info4['x'][names.index('sy_urban')]:.2f}")
    c1, c2 = res["c1"].set_index("zone"), res["c2"].set_index("zone")
    for z in B.ZONES:
        t = z.capitalize()
        out += mac(f"TestRmse{t}", f"{c1.loc[z, 'rmse_budget']:.2f}")
        out += mac(f"TestRmsePersist{t}", f"{c1.loc[z, 'rmse_persistence']:.2f}")
        out += mac(f"TestR{t}", f"{c1.loc[z, 'r']:.2f}")
        out += mac(f"TestSimTotal{t}", f"{c2.loc[z, 'budget_total_ft']:+.1f}")
        out += mac(f"TestObsTotal{t}", f"{c2.loc[z, 'observed_total_ft']:+.1f}")
        r = lv.set_index("zone").loc[z]
        out += mac(f"Bench{t}", f"{r.rmse_budget:.2f}")
        out += mac(f"Bench{t}Adwr", f"{r.rmse_adwr:.2f}")
        out += mac(f"Bench{t}Ratio", f"{100 * (r.ratio - 1):+.0f}")
        out += mac(f"Bench{t}AdwrTotal", f"{r.adwr_total_ft:+.1f}")
        out += mac(f"Bench{t}ObsTotal", f"{r.observed_total_ft:+.1f}")
    out += mac("UrbanNew", f"{u5_new:.2f}")
    out += mac("UrbanNewFour", f"{u4_new:.2f}")
    out += mac("UrbanMedian", f"{u5_med:.2f}")
    out += mac("UrbanMedianFour", f"{u4_med:.2f}")
    out += mac("UrbanTotalFour", f"{u4_tot:+.1f}")
    c2_4 = V.criterion_direction(s, run4, levels)[0].set_index("zone")
    out += mac("RiverTotalFour", f"{c2_4.loc['river', 'budget_total_ft']:+.1f}")
    for i in range(1, 5):
        out += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i - 1]}", pf(res[f"ok{i}"]))
    out += mac("Grav", f"{res['stat']:.1f}")
    out += mac("GravInside", int(res["c3"].inside_95.sum()))
    out += mac("LeverCorrect", int(res["c4"].correct.sum()))
    out += mac("LeverRuns", len(res["c4"]))
    out += mac("BenchGravPct", f"{100 * (f['stat_b'] / f['stat_a'] - 1):+.0f}")
    out += mac("BenchSame", "yes" if f["same"] else "no")
    out += mac("Similar", "meets" if f["similar"] else "does not meet")
    out += mac("CalOk", "yes" if cal_ok else "no")
    out += mac("Adopted", "replaces" if adopt else "does not replace")
    (GENERATED / "revision5_numbers.tex").write_text(out)

    pd.set_option("display.width", 200)
    print(urb.round(2).to_string())
    print(fit4.round(2).to_string())
    print(fit5.round(2).to_string())
    print(res["c1"].round(2).to_string())
    print(res["c2"].round(2).to_string())
    print(lv.round(2).to_string(), f)
    print(dict(u5_new=u5_new, u4_new=u4_new, u5_med=u5_med, u4_med=u4_med, cal_ok=cal_ok,
               adopt=adopt))
    print(out)


def figure(levels, urb, run, run4, s, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    yrs = range(B.CAL[0], V.TEST[1] + 1)
    med = levels[levels.zone == "urban"].set_index("year").median_rise_ft.reindex(yrs).fillna(0)
    area = urb.set_index("year").median_rise_ft.reindex(yrs).fillna(0)
    i = B.ZONES.index("urban")
    sim5 = pd.Series(B.observed_equivalent(s, run["dH"])[:, i], index=run["years"]).reindex(yrs)
    sim4 = pd.Series(B.observed_equivalent(s, run4["dH"])[:, i], index=run4["years"]).reindex(yrs)
    ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
    ax.plot(yrs, med.cumsum(), color=C_MED, lw=1.5, label="Measured, median well")
    ax.plot(yrs, area.cumsum(), color=C_AREA, lw=2, label="Measured, weighted by area")
    ax.plot(yrs, sim4.cumsum(), color=C_R4, lw=2, ls=(0, (4, 2)), label="Fourth revision")
    ax.plot(yrs, sim5.cumsum(), color=C_R5, lw=2, label="Fifth revision")
    ax.set_title("Urban zone", fontsize=9, color=TEXT, loc="left")
    ax.set_ylabel("Water level change since 1984 (ft)", color=TEXT, fontsize=9)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
