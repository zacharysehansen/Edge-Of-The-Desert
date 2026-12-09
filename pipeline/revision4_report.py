"""Fourth budget revision: CAP recharge counted twice in the effluent reach.

Run with  python -m pipeline.revision4_report  (after validation_report and
benchmark_report). Built after the test, on December 8, 2026, when ADWR's
daily effluent discharge from the Ina Road and Roger Road plants (1989 to
2008) arrived (publication results, "Effluent discharge and a double count").

- Reads ADWR's plant discharge (pipeline/effluent.py) and sets it beside the
  ADWR model's effluent reach recharge and the Cortaro and Trico Road gages.
- Finds the effluent reach cells that carry the Lower Santa Cruz Replenishment
  Project's recharge outside its outline (budget_inputs.double_counted_cells)
  and takes their recharge out of the effluent reach term from 1993, the year
  facility recharge starts coming from ADWR's accounting.
- Refits the gage submodel to the corrected term by the same leave one out
  rule, rebuilds the inputs, calibrates the tested budget's twelve parameters
  on 1985 to 2010 and scores 2011 to 2024 with the four criteria and the
  benchmark rule. Nothing else changes.
- For the record, scores submodels that use plant discharge over the years
  it covers. They cannot be used, since plant discharge stops in 2008.

Writes publication/generated/revision4_effluent.csv, revision4_levels.csv,
budget_inputs_2011_2024_revised4.csv, revision4_gravity.csv and
revision4_levers.csv (read by adwr_revision4_report),
revision4_benchmark.csv, budget_params_revised4.json and revision4_numbers.tex,
and publication/figures/revision4_effluent.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import adwr_model as am, benchmark_report as br_, budget as B  # noqa: E402
from pipeline import budget_inputs as bi, budget_report as brep, effluent as ef, fetch  # noqa: E402
from pipeline import validation as V, validation_report as vr  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
C_PLANT, C_OLD, C_NEW, C_GAGE = "#191919", "#f47230", "#257de0", "#9a9a9a"


def replace_effluent(inputs: pd.DataFrame, pred: pd.Series, dbl: pd.Series) -> pd.DataFrame:
    """Inputs with the river zone's effluent reach term rebuilt: the refitted
    gage submodel where the tested budget used a submodel, and the model's
    value less the double count where it used the model's value."""
    out = inputs.copy()
    m = (out.term == "recharge_effluent_reach") & (out.zone == "river")
    for i in out.index[m]:
        y = out.at[i, "year"]
        if out.at[i, "source"] in ("gage", "gage submodel"):
            out.at[i, "af"] = pred.loc[y]
        else:
            out.at[i, "af"] -= dbl.get(y, 0.0)
    return out


def plant_forms(target, plants, cortaro, trico):
    one = np.ones_like(plants)
    return {
        "cortaro": np.c_[one, cortaro],
        "cortaro and trico": np.c_[one, cortaro, trico],
        "plants": np.c_[one, plants],
        "plants and trico": np.c_[one, plants, trico],
        "plants, cortaro and trico": np.c_[one, plants, cortaro, trico],
    }


def build():
    b, test_inputs, inputs, grav = vr.build()
    d = fetch.adwr_tucson_model()
    inp = d / "tuc2010" / "Input"
    m = am.load_model(inp)
    _, lat = am.cell_lonlat()
    zone = am.cell_zones()
    active = (m.bas6.ibound.array > 0).any(axis=0)
    rch = am.recharge_af(m)
    cls = am.mark_effluent_reach(am.classify_recharge(rch), zone, lat)
    wells = am.read_wells(inp / "tuc2010q10.wel")
    fac = am.facility_cells(bi.load_facilities(fetch.recharge_facilities()))
    st, _ = bi.model_terms(rch, cls, zone, wells, active, fac)
    cells = bi.double_counted_cells(rch, cls, fac, active)
    dbl = bi.double_counted_af(rch, cells)
    eff_old = st[(st.term == "recharge_effluent_reach") & (st.zone == "river")].set_index("year").af
    eff_new = bi.remove_double_count(st, dbl)
    eff_new = eff_new[(eff_new.term == "recharge_effluent_reach")
                      & (eff_new.zone == "river")].set_index("year").af
    fit = bi.fit_effluent(eff_new, b["gages"])
    pred = bi.predict_effluent(fit, b["gages"])
    full = replace_effluent(inputs, pred, dbl)

    # share of the 2010 effluent reach pattern in the double counted cells,
    # which ADWR's extended runs scale for the test years
    con = np.zeros(zone.shape, bool)
    con[fac[fac.constructed].row.values, fac[fac.constructed].col.values] = True
    r10 = rch[2010 - am.FIRST_YEAR]
    reach10 = r10[(cls == "effluent_reach") & (zone == "river") & active & ~con].sum()
    share10 = sum(r10[c] for c in cells) / reach10

    plants = ef.annual(ef.read_daily(fetch.adwr_effluent()))
    return dict(b=b, grav=grav, inputs=full, cells=cells, dbl=dbl, eff_old=eff_old,
                eff_new=eff_new, fit=fit, pred=pred, plants=plants, share10=share10)


def effluent_table(x) -> pd.DataFrame:
    b = x["b"]
    years = range(1985, V.TEST[1] + 1)
    t = pd.DataFrame(index=pd.Index(years, name="year"))
    t["plants_af"] = x["plants"].plants
    t["ina_af"] = x["plants"].ina
    t["roger_af"] = x["plants"].roger
    t["cortaro_af"] = b["gages"].cortaro
    t["trico_af"] = b["gages"].trico
    t["model_reach_af"] = x["eff_old"]
    t["double_count_af"] = x["dbl"]
    t["model_reach_corrected_af"] = x["eff_new"]
    t["submodel_tested_af"] = bi.predict_effluent(b["eff_fit"], b["gages"])
    t["submodel_revised4_af"] = x["pred"]
    return t.reset_index()


def figure(t, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    a = t[t.year.between(1990, 2010)]
    ax = axes[0]
    ax.plot(a.year, a.plants_af / 1e3, color=C_PLANT, lw=2, label="Discharged by the two plants")
    ax.plot(a.year, a.cortaro_af / 1e3, color=C_GAGE, lw=1.2, label="Flow at Cortaro")
    ax.plot(a.year, a.model_reach_af / 1e3, color=C_OLD, lw=2, ls=(0, (4, 2)),
            label="ADWR model, effluent reach")
    ax.plot(a.year, a.model_reach_corrected_af / 1e3, color=C_NEW, lw=2,
            label="Same, double count removed")
    ax.set_ylim(0, 120)
    ax.set_title("Effluent and recharge below Roger Road, 1990 to 2010", fontsize=9, color=TEXT, loc="left")
    ax.set_ylabel("Thousand acre feet a year", fontsize=8, color=TEXT2)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax = axes[1]
    c = t[t.year.between(1991, V.TEST[1])]
    ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
    ax.plot(c.year, c.submodel_tested_af / 1e3, color=C_OLD, lw=2, ls=(0, (4, 2)),
            label="Tested budget's submodel")
    ax.plot(c.year, c.submodel_revised4_af / 1e3, color=C_NEW, lw=2, label="Fourth revision's submodel")
    ax.set_ylim(0, 120)
    ax.set_title("Effluent reach recharge in the budget", fontsize=9, color=TEXT, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for ax in axes:
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    x = build()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    cal = full[full.year <= B.CAL[1]]
    s = B.setup_from_inputs(cal, b["area_km2"], b["flows"], b["zh"], b["sy"], b["weights"])
    p, info = B.calibrate(s, b["levels"], sy0)
    run, res = vr.score(dict(s=s, p=p, levels=b["levels"]), full, grav)
    lt = vr.levels_table(s, run, b["levels"])
    lv, f = br_.compare(lt, res["c3"], res["c4"])
    fit_new, _ = brep.fit_stats(s, p, b["levels"])
    fit_old, _ = brep.fit_stats(b["s"], b["p"], b["levels"])
    bench_old = pd.read_csv(GENERATED / "benchmark.csv").set_index("zone")

    t = effluent_table(x)
    # plant discharge forms, for the record only (no plant data after 2008)
    k = t.dropna(subset=["plants_af", "cortaro_af", "trico_af", "model_reach_corrected_af"])
    k = k[k.year <= 2010]
    forms = plant_forms(*(k[c].values for c in ("model_reach_corrected_af", "plants_af",
                                                 "cortaro_af", "trico_af")))
    y = k.model_reach_corrected_af.values
    rec = {n: (bi._loo_rmse(X, y), np.linalg.lstsq(X, y, rcond=None)[0]) for n, X in forms.items()}

    t.to_csv(GENERATED / "revision4_effluent.csv", index=False, float_format="%.0f")
    lt.to_csv(GENERATED / "revision4_levels.csv", index=False, float_format="%.3f")
    res["c3"].to_csv(GENERATED / "revision4_gravity.csv", index=False, float_format="%.3f")
    res["c4"].to_csv(GENERATED / "revision4_levers.csv", index=False, float_format="%.4f")
    ti4 = full[full.year.between(*V.TEST)]
    ti4.to_csv(GENERATED / "budget_inputs_2011_2024_revised4.csv", index=False, float_format="%.0f")
    lv.to_csv(GENERATED / "revision4_benchmark.csv", index=False, float_format="%.3f")
    bb = dict(b, s=s, eff_fit=x["fit"])
    pj = brep.params_json(bb, info)
    pj["double_counted_cells"] = [list(c) for c in x["cells"]]
    (GENERATED / "budget_params_revised4.json").write_text(json.dumps(pj, indent=1))
    figure(t, FIGURES / "revision4_effluent.pdf")

    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    ti = t.set_index("year")
    out = "% Written by pipeline/revision4_report.py. Do not edit.\n"
    pl = ti.plants_af.dropna()
    out += mac("EffPlantFirst", int(pl.index.min()))
    out += mac("EffPlantLast", int(pl.index.max()))
    out += mac("EffPlantMin", f"{pl.min():,.0f}")
    out += mac("EffPlantMax", f"{pl.max():,.0f}")
    out += mac("EffPlantMean", f"{pl.mean():,.0f}")
    dly = ef.read_daily(fetch.adwr_effluent())
    out += mac("EffRepairedDays", int(dly.repaired.sum()))
    out += mac("EffDays", len(dly))
    ratio = ti.cortaro_af / ti.plants_af
    out += mac("EffCortaroRatioMedian", f"{ratio.dropna().median():.2f}")
    out += mac("EffCortaroRatioLow", f"{ratio.dropna().min():.2f}")
    p1, p2 = (1991, 2000), (2001, 2008)
    for tag, (a0, a1) in (("Ninety", p1), ("Two", p2)):
        sl = ti.loc[a0:a1]
        out += mac(f"EffPlants{tag}", f"{sl.plants_af.mean():,.0f}")
        out += mac(f"EffReach{tag}", f"{sl.model_reach_af.mean():,.0f}")
        out += mac(f"EffReachCorr{tag}", f"{sl.model_reach_corrected_af.mean():,.0f}")
        out += mac(f"EffCortaro{tag}", f"{sl.cortaro_af.mean():,.0f}")
    out += mac("EffCorrPlantsReach", f"{ti[['plants_af', 'model_reach_af']].dropna().corr().iloc[0, 1]:.2f}")
    out += mac("EffCorrCortaroReach", f"{ti.loc[1991:2010, ['cortaro_af', 'model_reach_af']].dropna().corr().iloc[0, 1]:.2f}")
    above = ti.loc[1991:2008]
    above = above[above.model_reach_af > above.plants_af]
    out += mac("EffReachAbovePlantsYears", len(above))
    out += mac("EffReachAbovePlantsList", ", ".join(str(int(v)) for v in above.index))
    dbl = x["dbl"]
    out += mac("DblCells", len(x["cells"]))
    out += mac("DblMeanCal", f"{dbl.loc[1993:2010].mean():,.0f}")
    out += mac("DblMeanLate", f"{dbl.loc[2005:2010].mean():,.0f}")
    out += mac("DblMax", f"{dbl.max():,.0f}")
    out += mac("DblShareTwentyTen", f"{100 * x['share10']:.0f}")
    fo, fn = b["eff_fit"], x["fit"]
    out += mac("EffOldForm", fo["form"])
    out += mac("EffNewForm", fn["form"])
    out += mac("EffNewRsq", f"{fn['r2']:.2f}")
    out += mac("EffNewIntercept", f"{fn['coef'][0]:,.0f}")
    out += mac("EffNewSlope", f"{fn['coef'][1]:.2f}")
    out += mac("EffOldLoo", f"{fo['loo_rmse']:,.0f}")
    out += mac("EffNewLoo", f"{fn['loo_rmse']:,.0f}")
    tt = ti.loc[V.TEST[0]:V.TEST[1]]
    out += mac("EffTestOldMean", f"{tt.submodel_tested_af.mean():,.0f}")
    out += mac("EffTestNewMean", f"{tt.submodel_revised4_af.mean():,.0f}")
    cc = ti.loc[1985:2010]
    out += mac("EffCalOldMean", f"{cc.submodel_tested_af.fillna(cc.model_reach_af).mean():,.0f}")
    out += mac("EffCalNewMean", f"{cc.submodel_revised4_af.fillna(cc.model_reach_corrected_af).mean():,.0f}")
    out += mac("EffPlantYears", len(k))
    out += mac("EffPlantLooCortaro", f"{rec['cortaro'][0]:,.0f}")
    out += mac("EffPlantLooPlants", f"{rec['plants'][0]:,.0f}")
    out += mac("EffPlantLooAll", f"{rec['plants, cortaro and trico'][0]:,.0f}")
    out += mac("EffPlantCoefAll", f"{rec['plants, cortaro and trico'][1][1]:.2f}")
    out += mac("EffPlantCoefPlants", f"{rec['plants'][1][1]:.2f}")
    out += mac("RevFourCost", f"{info['cost']:.2f}")
    out += mac("RevFourCostOld", f"{b['info']['cost']:.2f}")
    on_bound = sum(np.isclose(v, lo) or np.isclose(v, hi)
                   for v, lo, hi in zip(info["x"], info["lo"], info["hi"]))
    out += mac("RevFourOnBound", int(on_bound))
    names = B.names()
    for i, z in enumerate(B.ZONES):
        tz = z.capitalize()
        out += mac(f"RevFourSy{tz}", f"{info['x'][i]:.2f}")
        a, o = fit_new.set_index("zone").loc[z], fit_old.set_index("zone").loc[z]
        out += mac(f"RevFourCalRmse{tz}", f"{a.rmse:.2f}")
        out += mac(f"RevFourCalRmseOld{tz}", f"{o.rmse:.2f}")
        out += mac(f"RevFourCalSim{tz}", f"{a.sim_total:+.1f}")
        out += mac(f"RevFourCalSimOld{tz}", f"{o.sim_total:+.1f}")
        out += mac(f"RevFourCalObs{tz}", f"{a.obs_total:+.1f}")
    out += mac("RevFourKUrbanRiver", f"{info['x'][names.index('k_urban_river')]:,.0f}")
    c1, c2 = res["c1"].set_index("zone"), res["c2"].set_index("zone")
    for z in B.ZONES:
        tz = z.capitalize()
        out += mac(f"RevFourTestRmse{tz}", f"{c1.loc[z, 'rmse_budget']:.2f}")
        out += mac(f"RevFourTestRmsePersist{tz}", f"{c1.loc[z, 'rmse_persistence']:.2f}")
        out += mac(f"RevFourTestSimTotal{tz}", f"{c2.loc[z, 'budget_total_ft']:+.1f}")
        out += mac(f"RevFourTestObsTotal{tz}", f"{c2.loc[z, 'observed_total_ft']:+.1f}")
        r = lv.set_index("zone").loc[z]
        out += mac(f"RevFourBench{tz}", f"{r.rmse_budget:.2f}")
        out += mac(f"RevFourBenchOld{tz}", f"{bench_old.loc[z, 'rmse_budget']:.2f}")
        out += mac(f"RevFourBenchAdwr{tz}", f"{r.rmse_adwr:.2f}")
        out += mac(f"RevFourBench{tz}Ratio", f"{100 * (r.ratio - 1):+.0f}")
        out += mac(f"RevFourBench{tz}Total", f"{r.budget_total_ft:+.1f}")
    for i in range(1, 5):
        out += mac(f"RevFourCriterion{['One', 'Two', 'Three', 'Four'][i - 1]}", pf(res[f"ok{i}"]))
    c3 = res["c3"]
    worst = c3.loc[c3.z.abs().idxmax()]
    out += mac("RevFourGrav", f"{res['stat']:.1f}")
    out += mac("RevFourGravCut", f"{res['cut']:.2f}")
    out += mac("RevFourGravInside", int(c3.inside_95.sum()))
    out += mac("RevFourGravWithoutWorst", f"{res['stat'] - worst.z ** 2:.1f}")
    out += mac("RevFourGravWorstInterval", f"{int(worst.start)} to {int(worst.end)}")
    out += mac("RevFourGravWorstZone", worst.zone)
    out += mac("RevFourLeverCorrect", int(res["c4"].correct.sum()))
    out += mac("RevFourLeverRuns", len(res["c4"]))
    out += mac("RevFourBenchGravPct", f"{100 * (f['stat_b'] / f['stat_a'] - 1):+.0f}")
    out += mac("RevFourSimilar", "meets" if f["similar"] else "does not meet")
    (GENERATED / "revision4_numbers.tex").write_text(out)

    pd.set_option("display.width", 200)
    print(t.round(0).to_string())
    print({n: (round(v[0]), np.round(v[1], 3).tolist()) for n, v in rec.items()})
    print(fit_old.round(2).to_string())
    print(fit_new.round(2).to_string())
    print(res["c1"].round(2).to_string())
    print(res["c2"].round(2).to_string())
    print(c3.round(2).to_string())
    print(lv.round(2).to_string(), f)
    print(out)


if __name__ == "__main__":
    main()
