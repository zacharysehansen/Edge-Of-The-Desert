"""ADWR's model extended to 2024 and scored with the four criteria.

Run with  python -m pipeline.adwr_model_report  (after validation_report and
diagnosis_report's inputs exist). Rules fixed before the first run in the
publication (results, "ADWR's groundwater model as an alternative").

Writes publication/generated/adwr_model_*.csv and adwr_model_numbers.tex and
publication/figures/adwr_model_levels.pdf. Runs MODFLOW 13 times (the test run
and 12 lever runs) in a temporary folder.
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
from scipy.stats import chi2  # noqa: E402

from pipeline import adwr_model as am, adwr_run as R, budget as B, fetch  # noqa: E402
from pipeline import validation as V, water_levels as wl  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2, OBS, SIM = "#191919", "#666666", "#191919", "#7a4fc9"
LABELS = {"recharge": "Recharge zone (Avra Valley)", "urban": "Urban zone", "river": "River zone"}


def setup():
    src = fetch.adwr_tucson_model() / "tuc2010" / "Input"
    m = R.load(src)
    zone = am.cell_zones()
    _, lat = am.cell_lonlat()
    fac = am.facility_cells(json.loads(fetch.recharge_facilities().read_text())["features"])
    ti = pd.read_csv(GENERATED / "budget_inputs_2011_2024.csv", keep_default_na=False)
    return src, m, zone, R.Base(m, zone, lat, fac), ti


def _one(args):
    """Build, run and reduce one model run (in a worker process)."""
    src, ti, scale, ws = args
    _, m, zone, base, _ = setup()
    notes = R.build(base, ti, Path(ws), src, scale=scale)
    R.run(Path(ws))
    h = R.heads(Path(ws))
    ib, botm = m.bas6.ibound.array, m.dis.botm.array
    tw = {y: R.top_wet(a, ib, botm) for y, a in h.items()}
    return scale, notes, h, tw


def run_all(src, ti, workers=4):
    scales = [None] + [{(z, k): f} for z in B.ZONES for k in ("pumping", "recharge")
                       for f in (1 + V.LEVER_STEP, 1 - V.LEVER_STEP)]
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(src, ti, sc, Path(tmp) / f"run{i}") for i, sc in enumerate(scales)]
        for j in jobs:
            j[3].mkdir()
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(_one, jobs))


def well_changes(tw: dict, wells: pd.DataFrame) -> pd.DataFrame:
    """Measured and simulated rise for each measured well year inside the grid."""
    w = wells[wells.in_grid & wells.zone.isin(B.ZONES) & (wells.year > am.FIRST_YEAR)
              & (wells.year <= max(tw))].copy()
    w["sim_ft"] = [tw[y][r, c] - tw[y - 1][r, c] for y, r, c in zip(w.year, w.row, w.col)]
    return w.dropna(subset=["sim_ft"])


def zone_series(wc: pd.DataFrame) -> pd.DataFrame:
    g = wc.groupby(["zone", "year"])
    s = pd.DataFrame({"observed_ft": g.rise_ft.median(), "simulated_ft": g.sim_ft.median(),
                      "n_wells": g.size()}).reset_index()
    return s[s.n_wells >= wl.MIN_WELLS]


def criteria_levels(ser: pd.DataFrame, y0: int, y1: int):
    rows = []
    for z in B.ZONES:
        t = ser[(ser.zone == z)].set_index("year")
        yrs = [y for y in range(y0, y1 + 1) if y in t.index and y - 1 in t.index]
        o, q = t.loc[yrs, "observed_ft"].values, t.loc[yrs, "simulated_ft"].values
        pers = t.loc[[y - 1 for y in yrs], "observed_ft"].values
        all_y = [y for y in range(y0, y1 + 1) if y in t.index]
        rows.append({"zone": z, "years": len(yrs), "rmse_model": np.sqrt(np.mean((o - q) ** 2)),
                     "rmse_persistence": np.sqrt(np.mean((o - pers) ** 2)),
                     "r": np.corrcoef(o, q)[0, 1],
                     "observed_total_ft": t.loc[all_y, "observed_ft"].sum(),
                     "model_total_ft": t.loc[all_y, "simulated_ft"].sum()})
    t = pd.DataFrame(rows)
    t["beats"] = t.rmse_model < t.rmse_persistence
    t["same_sign"] = np.sign(t.observed_total_ft) == np.sign(t.model_total_ft)
    ok1 = bool(t[t.zone.isin(["urban", "recharge"])].beats.all())
    return t, ok1, bool(t.same_sign.all())


def gravity(h, m, zone, grav):
    ib, top, botm = m.bas6.ibound.array, m.dis.top.array, m.dis.botm.array
    sy, ss = m.upw.sy.array, m.upw.ss.array
    g = grav.copy()
    g["model_ft"] = [R.storage_ft(h[a], h[b], zone == z, ib, top, botm, sy, ss)
                     for a, b, z in zip(g.start, g.end, g.zone)]
    g["inside_95"] = g.model_ft.between(g.low95_ft, g.high95_ft)
    return g


def criterion_gravity(h, m, zone, grav):
    g = gravity(h, m, zone, grav[grav.network == "tucson"])
    g["z"] = (g.model_ft - g.mean_ft) / g.se_ft
    stat = float((g.z ** 2).sum())
    cut = float(chi2.ppf(V.CHI2_LEVEL, len(g)))
    return g, stat <= cut, stat, cut


def zone_mean(tw2024, zone, active):
    return np.array([np.nanmean(tw2024[(zone == z) & active]) for z in B.ZONES])


def criterion_levers(results, zone, active):
    base = zone_mean(results[0][3][V.TEST[1]], zone, active)
    rows = []
    for scale, _, _, tw in results[1:]:
        (z, kind), f = next(iter(scale.items()))
        d = zone_mean(tw[V.TEST[1]], zone, active) - base
        want = (-1 if kind == "pumping" else 1) * (1 if f > 1 else -1)
        i = B.ZONES.index(z)
        others = np.delete(d, i)
        ok = (np.sign(d[i]) == want) and np.all(others * want >= -1e-9)
        rows.append({"zone": z, "lever": kind, "factor": f,
                     **{f"dH2024_{zz}": v for zz, v in zip(B.ZONES, d)},
                     "smallest_wrong_way_ft": float(np.min(np.r_[others * want, 0.0])),
                     "correct": bool(ok)})
    t = pd.DataFrame(rows)
    return t, bool(t.correct.all())


def numbers_tex(c_test, c_cal, ok1, ok2, g, ok3, stat, cut, diag, lev, ok4, notes, wc) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\Adwr{name}}}{{{value}}}\n"

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    out = "% Written by pipeline/adwr_model_report.py. Do not edit.\n"
    for i, ok in enumerate((ok1, ok2, ok3, ok4)):
        out += macro(f"Criterion{['One', 'Two', 'Three', 'Four'][i]}", pf(ok))
    out += macro("TestPasses", pf(ok1 and ok2 and ok3 and ok4))
    for tag, c in (("Test", c_test), ("Cal", c_cal)):
        c = c.set_index("zone")
        for z, t in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
            out += macro(f"{tag}Rmse{t}", f"{c.loc[z, 'rmse_model']:.2f}")
            out += macro(f"{tag}RmsePersist{t}", f"{c.loc[z, 'rmse_persistence']:.2f}")
            out += macro(f"{tag}R{t}", f"{c.loc[z, 'r']:.2f}")
            out += macro(f"{tag}ObsTotal{t}", f"{c.loc[z, 'observed_total_ft']:+.1f}")
            out += macro(f"{tag}SimTotal{t}", f"{c.loc[z, 'model_total_ft']:+.1f}")
    out += macro("GravChiSq", f"{stat:.1f}")
    out += macro("GravChiCut", f"{cut:.2f}")
    out += macro("GravInside", int(g.inside_95.sum()))
    worst = g.loc[g.z.abs().idxmax()]
    out += macro("GravWorstZone", worst.zone)
    out += macro("GravWorstInterval", f"{int(worst.start)} to {int(worst.end)}")
    out += macro("GravWorstModel", f"{worst.model_ft:+.1f}")
    out += macro("GravWorstObs", f"{worst.mean_ft:+.1f}")
    out += macro("GravChiSqWithoutWorst", f"{stat - worst.z ** 2:.1f}")
    out += macro("GravRiverDiagInside", int(diag.inside_95.sum()))
    out += macro("GravRiverDiagCount", len(diag))
    out += macro("LeverCorrect", int(lev.correct.sum()))
    out += macro("LeverRuns", len(lev))
    out += macro("InputNotes", len(notes))
    t = wc[wc.year.between(*V.TEST)]
    out += macro("TestWellYears", len(t))
    out += macro("TestWells", t.site.nunique())
    return out


def figure(ser, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, z in zip(axes, B.ZONES):
        t = ser[(ser.zone == z) & (ser.year >= B.CAL[0])].set_index("year").reindex(
            range(B.CAL[0], V.TEST[1] + 1))
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        ax.plot(t.index, t.observed_ft.fillna(0).cumsum(), color=OBS, lw=2,
                label="Measured (median of wells in the model area)")
        ax.plot(t.index, t.simulated_ft.fillna(0).cumsum(), color=SIM, lw=2, ls=(0, (4, 2)),
                label="ADWR model at the same wells")
        ax.set_title(LABELS[z], fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("Water level change since 1984 (ft)", color=TEXT, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    from pipeline import diagnosis_report as dr

    src, m, zone, base, ti = setup()
    results = run_all(src, ti)
    _, notes, h, tw = results[0]
    wells, _ = dr.well_table()
    wc = well_changes(tw, wells)
    ser = zone_series(wc)
    c_test, ok1, ok2 = criteria_levels(ser, *V.TEST)
    c_cal, _, _ = criteria_levels(ser, *B.CAL)
    grav = pd.read_csv(GENERATED / "gravity_zone_intervals.csv")
    g, ok3, stat, cut = criterion_gravity(h, m, zone, grav)
    diag = gravity(h, m, zone, grav[(grav.network == "river") & (grav.n >= 3)])
    active = (m.bas6.ibound.array > 0).any(axis=0)
    lev, ok4 = criterion_levers(results, zone, active)
    ser.to_csv(GENERATED / "adwr_model_levels.csv", index=False, float_format="%.3f")
    pd.concat([c_test.assign(period="2011 to 2024"), c_cal.assign(period="1985 to 2010")]).to_csv(
        GENERATED / "adwr_model_criteria_levels.csv", index=False, float_format="%.3f")
    g.to_csv(GENERATED / "adwr_model_gravity.csv", index=False, float_format="%.3f")
    diag.to_csv(GENERATED / "adwr_model_gravity_river.csv", index=False, float_format="%.3f")
    lev.to_csv(GENERATED / "adwr_model_levers.csv", index=False, float_format="%.4f")
    (GENERATED / "adwr_model_numbers.tex").write_text(
        numbers_tex(c_test, c_cal, ok1, ok2, g, ok3, stat, cut, diag, lev, ok4, notes, wc))
    figure(ser, FIGURES / "adwr_model_levels.pdf")
    pd.set_option("display.width", 200)
    print("input notes:", notes)
    for t in (c_cal, c_test, g, diag, lev):
        print(t.round(3).to_string(), "\n")
    print((GENERATED / "adwr_model_numbers.tex").read_text())


if __name__ == "__main__":
    main()
