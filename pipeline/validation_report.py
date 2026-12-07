"""Ticket 07 outputs: the held out test on 2011 to 2024.

Run with  python -m pipeline.validation_report
(after test_years_report, gravity_report and budget_report's inputs exist)
Writes into publication/generated: budget_inputs_2011_2024.csv,
validation_persistence.csv, validation_direction.csv, validation_gravity.csv,
validation_gravity_river.csv, validation_levers.csv, validation_levels.csv and
validation_numbers.tex, and publication/figures/validation_levels.pdf and
validation_gravity.pdf.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import budget as B, budget_inputs as bi, budget_report as br, fetch  # noqa: E402
from pipeline import recharge as r, validation as V  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
OBS, SIM, REV, REV2 = "#191919", "#257de0", "#f47230", "#2a9d6e"
LABELS = {"recharge": "Recharge zone (Avra Valley)", "urban": "Urban zone", "river": "River zone"}


def build():
    b = br.build()
    st03 = pd.read_csv(GENERATED / "stresses_2011_2024.csv", keep_default_na=False)
    dash = r.load_dashboard(fetch.recharge_dashboard())
    deliv = pd.concat([r.cap_facility_deliveries(fetch.cap_monthly_reports()),
                       r.cap_facility_reports(fetch.cap_facility_reports(), range(2019, 2025))])
    phys = r.extend(r.physical_storage(dash), deliv.groupby("year").af.sum())
    fz = r.facility_zones(fetch.recharge_facilities())
    fac = bi.facility_recharge_test(phys, b["cap_shares"], r.effluent_constructed_shares(fz))
    clim = pd.read_csv(GENERATED / "climate_seasonal_by_zone.csv")
    test_inputs = bi.assemble_test(st03, fac, bi.predict_natural(b["nat_fit"], clim),
                                   bi.predict_effluent(b["eff_fit"], b["gages"]), b["inputs"])
    inputs = pd.concat([b["inputs"], test_inputs], ignore_index=True)
    grav = pd.read_csv(GENERATED / "gravity_zone_intervals.csv")
    return b, test_inputs, inputs, grav


def score(b, inputs, grav, p=None, levels=None):
    s = b["s"]
    levels = b["levels"] if levels is None else levels
    p = b["p"] if p is None else p
    run = V.simulate(s, p, inputs)
    c1, ok1 = V.criterion_persistence(s, run, levels)
    c2, ok2 = V.criterion_direction(s, run, levels)
    c3, ok3, stat, cut = V.criterion_gravity(s, run, grav)
    diag = V.gravity_diagnostic(s, run, grav)
    c4, ok4 = V.criterion_levers(s, p, inputs)
    return run, dict(c1=c1, ok1=ok1, c2=c2, ok2=ok2, c3=c3, ok3=ok3, stat=stat, cut=cut,
                     diag=diag, c4=c4, ok4=ok4)


def levels_table(s, run, levels):
    sim = pd.DataFrame(B.observed_equivalent(s, run["dH"]), index=run["years"], columns=B.ZONES)
    obs = V._observed(levels)
    rows = []
    for y in range(B.CAL[0], V.TEST[1] + 1):
        for z in B.ZONES:
            o = obs.loc[y, z] if y in obs.index else np.nan
            rows.append({"year": y, "zone": z, "observed_ft": o, "budget_ft": sim.loc[y, z],
                         "period": "test" if y >= V.TEST[0] else "calibration"})
    return pd.DataFrame(rows)


def numbers_tex(res, test_inputs, prefix="") -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{prefix}{name}}}{{{value}}}\n"

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    tag = {"recharge": "Recharge", "urban": "Urban", "river": "River"}
    out = "% Written by pipeline/validation_report.py. Do not edit.\n" if not prefix else ""
    for i in range(1, 5):
        out += macro(f"Criterion{['One', 'Two', 'Three', 'Four'][i - 1]}", pf(res[f"ok{i}"]))
    out += macro("TestPasses", pf(all(res[f"ok{i}"] for i in range(1, 5))))
    c1 = res["c1"].set_index("zone")
    c2 = res["c2"].set_index("zone")
    for z, t in tag.items():
        out += macro(f"TestRmse{t}", f"{c1.loc[z, 'rmse_budget']:.2f}")
        out += macro(f"TestRmsePersist{t}", f"{c1.loc[z, 'rmse_persistence']:.2f}")
        out += macro(f"TestNse{t}", f"{c1.loc[z, 'nse']:.2f}")
        out += macro(f"TestR{t}", f"{c1.loc[z, 'r']:.2f}")
        out += macro(f"TestObsTotal{t}", f"{c2.loc[z, 'observed_total_ft']:+.1f}")
        out += macro(f"TestSimTotal{t}", f"{c2.loc[z, 'budget_total_ft']:+.1f}")
    c3 = res["c3"]
    out += macro("GravChiSq", f"{res['stat']:.1f}")
    out += macro("GravChiCut", f"{res['cut']:.2f}")
    out += macro("GravInside", int(c3.inside_95.sum()))
    out += macro("GravCount", len(c3))
    worst = c3.loc[c3.z.abs().idxmax()]
    out += macro("GravWorstZone", worst.zone)
    out += macro("GravWorstInterval", f"{int(worst.start)} to {int(worst.end)}")
    out += macro("GravWorstBudget", f"{worst.budget_ft:+.1f}")
    out += macro("GravWorstObs", f"{worst.mean_ft:+.1f}")
    out += macro("GravChiSqWithoutWorst", f"{res['stat'] - worst.z ** 2:.1f}")
    d = res["diag"]
    out += macro("GravRiverDiagInside", int(d.inside_95.sum()))
    out += macro("GravRiverDiagCount", len(d))
    c4 = res["c4"]
    out += macro("LeverRuns", len(c4))
    out += macro("LeverCorrect", int(c4.correct.sum()))
    eff = test_inputs[test_inputs.term == "recharge_effluent_reach"].af.mean()
    out += macro("TestEffluentMean", f"{eff:,.0f}")
    return out


def _style(ax):
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)


def figure_levels(lt, path, lt_rev=None, lt_rev2=None):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, z in zip(axes, B.ZONES):
        t = lt[lt.zone == z].sort_values("year")
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        ax.plot(t.year, t.observed_ft.fillna(0).cumsum(), color=OBS, lw=2, label="Measured (median well)")
        ax.plot(t.year, t.budget_ft.cumsum(), color=SIM, lw=2, ls=(0, (4, 2)), label="Tested budget")
        if lt_rev is not None:
            u = lt_rev[lt_rev.zone == z].sort_values("year")
            ax.plot(u.year, u.budget_ft.cumsum(), color=REV, lw=2, ls=(0, (1, 1.5)),
                    label="Revised budget (built after the test)")
        if lt_rev2 is not None:
            u = lt_rev2[lt_rev2.zone == z].sort_values("year")
            ax.plot(u.year, u.observed_ft.fillna(0).cumsum(), color=OBS, lw=1.2, alpha=0.55,
                    label="Measured (wells in simulated area, declustered)")
            ax.plot(u.year, u.budget_ft.cumsum(), color=REV2, lw=2, ls=(0, (6, 1.5, 1, 1.5)),
                    label="Second revision (fitted to declustered)")
        ax.set_title(LABELS[z], fontsize=9, color=TEXT, loc="left")
        _style(ax)
    axes[0].set_ylabel("Water level change since 1984 (ft)", color=TEXT, fontsize=9)
    axes[0].text(V.TEST[0], axes[0].get_ylim()[1], " test", va="top", fontsize=8, color=TEXT2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def figure_gravity(c3, path, c3_rev=None, c3_rev2=None):
    labels = [f"{a} to {b}" for a, b in c3[["start", "end"]].drop_duplicates().itertuples(index=False)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, z in zip(axes, B.ZONES):
        t = c3[c3.zone == z].sort_values("start")
        x = np.arange(len(t))
        ax.errorbar(x - 0.08, t.mean_ft, yerr=1.96 * t.se_ft, fmt="o", ms=6, color=OBS, lw=1.5,
                    capsize=3, label="Gravity (95 percent interval)")
        ax.plot(x + 0.08, t.budget_ft, "s", ms=7, color=SIM, label="Tested budget")
        if c3_rev is not None:
            u = c3_rev[c3_rev.zone == z].sort_values("start")
            ax.plot(x + 0.22, u.budget_ft, "D", ms=6, color=REV, label="Revised budget")
        if c3_rev2 is not None:
            u = c3_rev2[c3_rev2.zone == z].sort_values("start")
            ax.plot(x + 0.36, u.budget_ft, "^", ms=7, color=REV2, label="Second revision")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(x, labels)
        ax.set_title(LABELS[z], fontsize=9, color=TEXT, loc="left")
        _style(ax)
    axes[0].set_ylabel("Storage change (ft of water)", color=TEXT, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    b, test_inputs, inputs, grav = build()
    run, res = score(b, inputs, grav)
    lt = levels_table(b["s"], run, b["levels"])
    test_inputs.to_csv(GENERATED / "budget_inputs_2011_2024.csv", index=False, float_format="%.0f")
    res["c1"].to_csv(GENERATED / "validation_persistence.csv", index=False, float_format="%.3f")
    res["c2"].to_csv(GENERATED / "validation_direction.csv", index=False, float_format="%.3f")
    res["c3"].to_csv(GENERATED / "validation_gravity.csv", index=False, float_format="%.3f")
    res["diag"].to_csv(GENERATED / "validation_gravity_river.csv", index=False, float_format="%.3f")
    res["c4"].to_csv(GENERATED / "validation_levers.csv", index=False, float_format="%.4f")
    lt.to_csv(GENERATED / "validation_levels.csv", index=False, float_format="%.3f")
    run_rev, rev = score(b, inputs, grav, b["p_rev"])
    lt_rev = levels_table(b["s"], run_rev, b["levels"])
    for k, name in (("c1", "persistence"), ("c2", "direction"), ("c3", "gravity"),
                    ("diag", "gravity_river"), ("c4", "levers")):
        rev[k].to_csv(GENERATED / f"validation_{name}_revised.csv", index=False, float_format="%.4f")
    lt_rev.to_csv(GENERATED / "validation_levels_revised.csv", index=False, float_format="%.3f")
    run2, rev2 = score(b, inputs, grav, b["p_rev2"], b["levels2"])
    lt2 = levels_table(b["s"], run2, b["levels2"])
    for k, name in (("c1", "persistence"), ("c2", "direction"), ("c3", "gravity"),
                    ("diag", "gravity_river"), ("c4", "levers")):
        rev2[k].to_csv(GENERATED / f"validation_{name}_revised2.csv", index=False, float_format="%.4f")
    lt2.to_csv(GENERATED / "validation_levels_revised2.csv", index=False, float_format="%.3f")
    # diagnostic: second revision against the original median series
    d1, _ = V.criterion_persistence(b["s"], run2, b["levels"])
    d2, _ = V.criterion_direction(b["s"], run2, b["levels"])
    diag2 = d1.merge(d2, on="zone")
    diag2.to_csv(GENERATED / "validation_revised2_vs_median.csv", index=False, float_format="%.3f")
    dt = "".join(f"\\newcommand{{\\RevTwoVsMedianRmse{t}}}{{{r.rmse_budget:.2f}}}\n"
                 f"\\newcommand{{\\RevTwoVsMedianTotal{t}}}{{{r.budget_total_ft:+.1f}}}\n"
                 for t, r in zip(("Recharge", "Urban", "River"), diag2.set_index("zone").loc[B.ZONES].itertuples()))
    (GENERATED / "validation_numbers.tex").write_text(
        numbers_tex(res, test_inputs) + numbers_tex(rev, test_inputs, prefix="Rev")
        + numbers_tex(rev2, test_inputs, prefix="RevTwo") + dt)
    figure_levels(lt, FIGURES / "validation_levels.pdf", lt_rev)
    figure_levels(lt, FIGURES / "validation_levels_revised2.pdf", None, lt2)
    figure_gravity(res["c3"], FIGURES / "validation_gravity.pdf", rev["c3"], rev2["c3"])
    rev = rev2
    res = rev  # print the revised tables below
    pd.set_option("display.width", 200)
    for k in ("c1", "c2", "c3", "diag", "c4"):
        print(res[k].round(3).to_string(), "\n")
    print((GENERATED / "validation_numbers.tex").read_text())


if __name__ == "__main__":
    main()
