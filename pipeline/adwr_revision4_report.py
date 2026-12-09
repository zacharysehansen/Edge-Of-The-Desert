"""ADWR's model extended to 2024 again, without the effluent reach double count.

Run with  python -m pipeline.adwr_revision4_report  (after revision4_report).
Built after the test, December 8, 2026 (publication results, "ADWR's model
without the double count").

The rules of adwr_run and adwr_model_report hold, with two changes, both the
correction of revision 4:
- The test year inputs are revision 4's (budget_inputs_2011_2024_revised4.csv),
  which differ from the tested inputs only in the effluent reach term.
- The two effluent reach cells that carry the Lower Santa Cruz Replenishment
  Project's recharge (budget_inputs.double_counted_cells) are treated as that
  facility's cells. In 2011 to 2024 they keep their 1940 to 1984 mean plus a
  share of the zone's facility recharge in proportion to their 2010 recharge
  above that mean, and the effluent reach total is spread over the other reach
  cells only.
1940 to 2010 run unchanged from ADWR's files, as before. Scored with the four
criteria, and the benchmark rule is applied to revision 4 against this run.

Writes publication/generated/adwr_revised4_levels.csv, adwr_revised4_criteria_levels.csv,
adwr_revised4_gravity.csv, adwr_revised4_levers.csv, revision4_benchmark_adwr4.csv
and adwr_revision4_numbers.tex, and publication/figures/adwr_revision4_levels.pdf.
Runs MODFLOW 13 times.
"""

from __future__ import annotations

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import adwr_model as am, adwr_model_report as amr, adwr_run as R  # noqa: E402
from pipeline import benchmark_report as br_, budget as B, budget_inputs as bi  # noqa: E402
from pipeline import fetch, validation as V  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2, OBS, OLD, NEW = "#191919", "#666666", "#191919", "#7a4fc9", "#2a9d6e"
INPUTS = GENERATED / "budget_inputs_2011_2024_revised4.csv"


def setup():
    src = fetch.adwr_tucson_model() / "tuc2010" / "Input"
    m = R.load(src)
    zone = am.cell_zones()
    _, lat = am.cell_lonlat()
    fac = am.facility_cells(json.loads(fetch.recharge_facilities().read_text())["features"])
    rch = am.recharge_af(m)
    cls = am.mark_effluent_reach(am.classify_recharge(rch), zone, lat)
    active = (m.bas6.ibound.array > 0).any(axis=0)
    cells = bi.double_counted_cells(rch, cls, fac, active)
    extra = pd.DataFrame({"row": [c[0] for c in cells], "col": [c[1] for c in cells],
                          "name": bi.LSCRP, "constructed": True})
    fac4 = pd.concat([fac, extra], ignore_index=True)
    ti = pd.read_csv(INPUTS, keep_default_na=False)
    return src, m, zone, R.Base(m, zone, lat, fac4), ti, cells


def _one(args):
    src, scale, ws = args
    _, m, zone, base, ti, _ = setup()
    notes = R.build(base, ti, Path(ws), src, scale=scale)
    R.run(Path(ws))
    h = R.heads(Path(ws))
    ib, botm = m.bas6.ibound.array, m.dis.botm.array
    tw = {y: R.top_wet(a, ib, botm) for y, a in h.items()}
    return scale, notes, h, tw


def run_all(src, workers=4):
    scales = [None] + [{(z, k): f} for z in B.ZONES for k in ("pumping", "recharge")
                       for f in (1 + V.LEVER_STEP, 1 - V.LEVER_STEP)]
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(src, sc, Path(tmp) / f"run{i}") for i, sc in enumerate(scales)]
        for j in jobs:
            j[2].mkdir()
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(_one, jobs))


def figure(ser, old, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, z in zip(axes, B.ZONES):
        idx = range(B.CAL[0], V.TEST[1] + 1)
        t = ser[(ser.zone == z) & (ser.year >= B.CAL[0])].set_index("year").reindex(idx)
        o = old[(old.zone == z) & (old.year >= B.CAL[0])].set_index("year").reindex(idx)
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        ax.plot(t.index, t.observed_ft.fillna(0).cumsum(), color=OBS, lw=2,
                label="Measured (median of wells in the model area)")
        ax.plot(o.index, o.simulated_ft.fillna(0).cumsum(), color=OLD, lw=2, ls=(0, (4, 2)),
                label="ADWR model, tested inputs")
        ax.plot(t.index, t.simulated_ft.fillna(0).cumsum(), color=NEW, lw=2,
                label="ADWR model, double count removed")
        ax.set_title(amr.LABELS[z], fontsize=9, color=TEXT, loc="left")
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


def main():
    from pipeline import diagnosis_report as dr

    src, m, zone, base, ti, cells = setup()
    results = run_all(src)
    _, notes, h, tw = results[0]
    wells, _ = dr.well_table()
    wc = amr.well_changes(tw, wells)
    ser = amr.zone_series(wc)
    c_test, ok1, ok2 = amr.criteria_levels(ser, *V.TEST)
    c_cal, _, _ = amr.criteria_levels(ser, *B.CAL)
    grav = pd.read_csv(GENERATED / "gravity_zone_intervals.csv")
    g, ok3, stat, cut = amr.criterion_gravity(h, m, zone, grav)
    active = (m.bas6.ibound.array > 0).any(axis=0)
    lev, ok4 = amr.criterion_levers(results, zone, active)

    old_ser = pd.read_csv(GENERATED / "adwr_model_levels.csv")
    old_c = pd.read_csv(GENERATED / "adwr_model_criteria_levels.csv")
    old_c = old_c[old_c.period == "2011 to 2024"].set_index("zone")
    old_g = pd.read_csv(GENERATED / "adwr_model_gravity.csv")
    old_g = old_g[old_g.network == "tucson"]
    old_stat = float((((old_g.model_ft - old_g.mean_ft) / old_g.se_ft) ** 2).sum())
    a, o = ser[ser.year <= 2010], old_ser[old_ser.year <= 2010]
    assert len(a) == len(o) and np.allclose(a.simulated_ft.values, o.simulated_ft.values,
                                            atol=1e-3), "1940 to 2010 must match ADWR's unchanged run"

    ser.to_csv(GENERATED / "adwr_revised4_levels.csv", index=False, float_format="%.3f")
    pd.concat([c_test.assign(period="2011 to 2024"), c_cal.assign(period="1985 to 2010")]).to_csv(
        GENERATED / "adwr_revised4_criteria_levels.csv", index=False, float_format="%.3f")
    g.to_csv(GENERATED / "adwr_revised4_gravity.csv", index=False, float_format="%.3f")
    lev.to_csv(GENERATED / "adwr_revised4_levers.csv", index=False, float_format="%.4f")

    # benchmark: revision 4 against this run, by the rule fixed for the benchmark
    lv, f = br_.compare(pd.read_csv(GENERATED / "revision4_levels.csv"),
                        pd.read_csv(GENERATED / "revision4_gravity.csv"),
                        pd.read_csv(GENERATED / "revision4_levers.csv"), prefix="adwr_revised4")
    lv.to_csv(GENERATED / "revision4_benchmark_adwr4.csv", index=False, float_format="%.3f")

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731

    def mac(n, v):
        return f"\\newcommand{{\\AdwrFour{n}}}{{{v}}}\n"

    out = "% Written by pipeline/adwr_revision4_report.py. Do not edit.\n"
    for i, ok in enumerate((ok1, ok2, ok3, ok4)):
        out += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i]}", pf(ok))
    c = c_test.set_index("zone")
    for z in B.ZONES:
        t = z.capitalize()
        out += mac(f"TestRmse{t}", f"{c.loc[z, 'rmse_model']:.2f}")
        out += mac(f"TestRmseOld{t}", f"{old_c.loc[z, 'rmse_model']:.2f}")
        out += mac(f"TestRmsePersist{t}", f"{c.loc[z, 'rmse_persistence']:.2f}")
        out += mac(f"TestR{t}", f"{c.loc[z, 'r']:.2f}")
        out += mac(f"TestObsTotal{t}", f"{c.loc[z, 'observed_total_ft']:+.1f}")
        out += mac(f"TestSimTotal{t}", f"{c.loc[z, 'model_total_ft']:+.1f}")
        out += mac(f"TestSimTotalOld{t}", f"{old_c.loc[z, 'model_total_ft']:+.1f}")
        r = lv.set_index("zone").loc[z]
        out += mac(f"Bench{t}Budget", f"{r.rmse_budget:.2f}")
        out += mac(f"Bench{t}Adwr", f"{r.rmse_adwr:.2f}")
        out += mac(f"Bench{t}Ratio", f"{100 * (r.ratio - 1):+.0f}")
        out += mac(f"Bench{t}Within", "yes" if r.within else "no")
    worst = g.loc[g.z.abs().idxmax()]
    out += mac("GravChiSq", f"{stat:.1f}")
    out += mac("GravChiSqOld", f"{old_stat:.1f}")
    out += mac("GravChiCut", f"{cut:.2f}")
    out += mac("GravInside", int(g.inside_95.sum()))
    out += mac("GravChiSqWithoutWorst", f"{stat - worst.z ** 2:.1f}")
    out += mac("GravWorstInterval", f"{int(worst.start)} to {int(worst.end)}")
    out += mac("GravWorstZone", worst.zone)
    out += mac("GravWorstModel", f"{worst.model_ft:+.1f}")
    out += mac("GravWorstObs", f"{worst.mean_ft:+.1f}")
    out += mac("LeverCorrect", int(lev.correct.sum()))
    out += mac("LeverRuns", len(lev))
    out += mac("InputNotes", len(notes))
    out += mac("Cells", len(cells))
    out += mac("BenchGravBudget", f"{f['stat_b']:.1f}")
    out += mac("BenchGravAdwr", f"{f['stat_a']:.1f}")
    out += mac("BenchGravDiffPct", f"{100 * (f['stat_b'] / f['stat_a'] - 1):+.0f}")
    out += mac("BenchSame", "yes" if f["same"] else "no")
    out += mac("BenchSimilar", "meets" if f["similar"] else "does not meet")
    (GENERATED / "adwr_revision4_numbers.tex").write_text(out)
    figure(ser, old_ser, FIGURES / "adwr_revision4_levels.pdf")
    pd.set_option("display.width", 200)
    print("input notes:", notes)
    for t in (c_cal, c_test, g, lev, lv):
        print(t.round(3).to_string(), "\n")
    print(f)
    print(out)


if __name__ == "__main__":
    main()
