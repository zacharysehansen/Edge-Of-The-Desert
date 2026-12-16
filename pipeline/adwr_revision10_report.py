"""ADWR's model extended to 2024 with ADWR's Clearwater records (the tenth revision's inputs).

Run with  python -m pipeline.adwr_revision10_report  (after revision10_report).
Built after the test, December 16, 2026 (publication results, "ADWR's model
with the Clearwater records").

RULE, fixed before the run (2026-12-16).

Why. ADWR's model overshoots Avra Valley in the test years as the budget does
(+38.9 ft against +16.7 measured at its wells, without the double count).
Ticket 20 found the inputs the two share could not explain that. ADWR's
records of CAVSARP and SAVSARP now measure the two largest of those inputs,
and in the budget they took the overshoot from 25 to 18 ft.

Model. The run without the double count (adwr_revision4_report): ADWR's files
unchanged for 1940 to 2010, the two Lower Santa Cruz Replenishment Project
cells treated as facility cells, fixed heads and evapotranspiration held at
2010.

Inputs, 2011 to 2024. Revision 4's test inputs (the tested inputs without the
double count) changed exactly as the tenth budget revision changes them
(revision10_report.corrected): the recharge zone's CAP recharge becomes
ADWR's physical recharge at the two facilities, with the difference in the
river zone, and the recharge zone's recovery pumping becomes Tucson Water's
same year recovery there, with the difference taken from the urban and river
zones' recovery pumping in their ratio. Facility recharge goes on the zone's
facility cells by the standard rule (adwr_run).

Wells. Main run ("sector"): each pumping well is scaled by its own sector's
total in its zone (nearfar_attribution.sector_wells), with the sector totals of
stresses_2011_2024.csv corrected for recovery as above, so the Clearwater
recovery is pumped from the model's recovery wells in Avra Valley. Second run
("zone"): the standard rule, every pumping well in a zone scaled by the zone's
total, to separate the effect of the records from the effect of the well rule.

Scored. The four criteria on ADWR's own well series, as for its earlier runs
(levers on the main run, 12 more runs, a pumping lever scaling every sector in
its zone), set beside the run without the double count. The benchmark rule is
applied to the tenth budget revision against the main run. Nothing is adopted
or refit: this is a diagnostic of how much of ADWR's overshoot the records
explain.

Writes publication/generated/adwr_revised10_levels.csv, adwr_revised10_criteria_levels.csv,
adwr_revised10_gravity.csv, adwr_revised10_levers.csv, revision10_benchmark_adwr10.csv
and adwr_revision10_numbers.tex.
"""

from __future__ import annotations

import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import adwr_model as am, adwr_model_report as amr, adwr_run as R  # noqa: E402
from pipeline import adwr_revision4_report as a4, benchmark_report as br_, budget as B  # noqa: E402
from pipeline import nearfar_attribution as na, revision10_report as r10, validation as V  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402

PREFIX = "adwr_revised10"


def inputs10(ti4: pd.DataFrame) -> pd.DataFrame:
    out, _ = r10.corrected(ti4, r10.clearwater())
    return out


def sector_totals10(change: pd.DataFrame) -> dict:
    """Stresses' sector pumping by zone and year, with recovery corrected as in the tenth revision."""
    tot = na.sector_totals()
    for y, c in change.iterrows():
        t = tot[int(y)]
        ur = {z: t[(z, "municipal_recovery")] for z in ("urban", "river")}
        s = sum(ur.values())
        t[("recharge", "municipal_recovery")] = c.recovery_adwr_af
        for z in ur:
            t[(z, "municipal_recovery")] = ur[z] - c.recovery_change_af * ur[z] / s
    return tot


def _one(args):
    src, scale, wells, ws = args
    _, m, zone, base, ti4, _ = a4.setup()
    ti = inputs10(ti4)
    notes = []
    kw = {}
    if wells == "sector":
        sectors = na.well_sectors(m, src)
        _, change = r10.corrected(ti4, r10.clearwater())
        tot = sector_totals10(change)
        if scale:
            (z0, kind), f = next(iter(scale.items()))
            if kind == "pumping":
                tot = {y: {k: v * (f if k[0] == z0 else 1.0) for k, v in t.items()} for y, t in tot.items()}
        kw = dict(wells_fn=lambda y, t: na.sector_wells(base, sectors, tot[y], y, notes))
    notes += R.build(base, ti, Path(ws), src, scale=scale, **kw)
    R.run(Path(ws))
    h = R.heads(Path(ws))
    ib, botm = m.bas6.ibound.array, m.dis.botm.array
    tw = {y: R.top_wet(a, ib, botm) for y, a in h.items()}
    return scale, notes, h, tw


def run_all(src, workers=4):
    jobs = [(None, "sector"), (None, "zone")] + [
        ({(z, k): f}, "sector") for z in B.ZONES for k in ("pumping", "recharge")
        for f in (1 + V.LEVER_STEP, 1 - V.LEVER_STEP)]
    with tempfile.TemporaryDirectory() as tmp:
        args = []
        for i, (sc, wells) in enumerate(jobs):
            ws = Path(tmp) / f"run{i}"
            ws.mkdir()
            args.append((src, sc, wells, ws))
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(_one, args))


def score(h, tw, m, zone, wells, grav):
    wc = amr.well_changes(tw, wells)
    ser = amr.zone_series(wc)
    c_test, ok1, ok2 = amr.criteria_levels(ser, *V.TEST)
    g, ok3, stat, cut = amr.criterion_gravity(h, m, zone, grav)
    return ser, c_test.set_index("zone"), g, dict(ok1=ok1, ok2=ok2, ok3=ok3, stat=stat, cut=cut)


def budget10_tables():
    """The tenth budget revision's yearly change, gravity and lever tables, for the benchmark."""
    from pipeline import revision8_report as r8, validation_report as vr
    x, lv7 = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p, _ = B.calibrate(s, lv7, sy0)
    f10, _ = r10.corrected(full, r10.clearwater())
    run, res = vr.score(dict(s=s, p=p, levels=lv7), f10, grav, levels=lv7)
    return vr.levels_table(s, run, lv7), res["c3"], res["c4"]


def main():
    from pipeline import diagnosis_report as dr
    src, m, zone, _, _, _ = a4.setup()
    results = run_all(src)
    wells, _ = dr.well_table()
    grav = pd.read_csv(GENERATED / "gravity_zone_intervals.csv")
    S = {}
    for tag, (_, notes, h, tw) in (("sector", results[0]), ("zone", results[1])):
        S[tag] = score(h, tw, m, zone, wells, grav) + (notes,)
    ser, c, g, f, notes = S["sector"]
    active = (m.bas6.ibound.array > 0).any(axis=0)
    lev, ok4 = amr.criterion_levers([results[0]] + results[2:], zone, active)
    old = pd.read_csv(GENERATED / "adwr_revised4_criteria_levels.csv")
    old = old[old.period == "2011 to 2024"].set_index("zone")
    old_ser = pd.read_csv(GENERATED / "adwr_revised4_levels.csv")
    a, o = ser[ser.year <= 2010], old_ser[old_ser.year <= 2010]
    assert len(a) == len(o) and np.allclose(a.simulated_ft.values, o.simulated_ft.values, atol=1e-3), \
        "1940 to 2010 must match the earlier run"
    old_g = pd.read_csv(GENERATED / "adwr_revised4_gravity.csv")
    old_stat = float((old_g[old_g.network == "tucson"].z ** 2).sum())

    ser.to_csv(GENERATED / f"{PREFIX}_levels.csv", index=False, float_format="%.3f")
    pd.concat([c.reset_index().assign(run="sector"), S["zone"][1].reset_index().assign(run="zone")]).to_csv(
        GENERATED / f"{PREFIX}_criteria_levels.csv", index=False, float_format="%.3f")
    g.to_csv(GENERATED / f"{PREFIX}_gravity.csv", index=False, float_format="%.3f")
    lev.to_csv(GENERATED / f"{PREFIX}_levers.csv", index=False, float_format="%.4f")
    bl, bg, bv = budget10_tables()
    lv, fl = br_.compare(bl, bg, bv, prefix=PREFIX)
    lv.to_csv(GENERATED / "revision10_benchmark_adwr10.csv", index=False, float_format="%.3f")

    def mac(n, v):
        return f"\\newcommand{{\\AdwrTen{n}}}{{{v}}}\n"

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    out = "% Written by pipeline/adwr_revision10_report.py. Do not edit.\n"
    for i, ok in enumerate((f["ok1"], f["ok2"], f["ok3"], ok4)):
        out += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i]}", pf(ok))
    cz = S["zone"][1]
    for z in B.ZONES:
        t = z.capitalize()
        out += mac(f"TestRmse{t}", f"{c.loc[z, 'rmse_model']:.2f}")
        out += mac(f"TestRmseFour{t}", f"{old.loc[z, 'rmse_model']:.2f}")
        out += mac(f"TestRmsePersist{t}", f"{c.loc[z, 'rmse_persistence']:.2f}")
        out += mac(f"TestObsTotal{t}", f"{c.loc[z, 'observed_total_ft']:+.1f}")
        out += mac(f"TestSimTotal{t}", f"{c.loc[z, 'model_total_ft']:+.1f}")
        out += mac(f"TestSimTotalZone{t}", f"{cz.loc[z, 'model_total_ft']:+.1f}")
        out += mac(f"TestSimTotalFour{t}", f"{old.loc[z, 'model_total_ft']:+.1f}")
        r = lv.set_index("zone").loc[z]
        out += mac(f"Bench{t}Budget", f"{r.rmse_budget:.2f}")
        out += mac(f"Bench{t}Adwr", f"{r.rmse_adwr:.2f}")
        out += mac(f"Bench{t}Ratio", f"{100 * (r.ratio - 1):+.0f}")
    over = lambda cc: cc.loc["recharge", "model_total_ft"] - cc.loc["recharge", "observed_total_ft"]  # noqa: E731
    out += mac("OvershootFour", f"{over(old):.0f}")
    out += mac("OvershootTen", f"{over(c):.0f}")
    out += mac("OvershootZone", f"{over(cz):.0f}")
    out += mac("GravChiSq", f"{f['stat']:.1f}") + mac("GravChiSqFour", f"{old_stat:.1f}")
    out += mac("GravChiCut", f"{f['cut']:.2f}") + mac("GravInside", int(g.inside_95.sum()))
    out += mac("GravCount", len(g))
    out += mac("LeverCorrect", int(lev.correct.sum())) + mac("LeverRuns", len(lev))
    out += mac("InputNotes", len(notes))
    out += mac("BenchGravBudget", f"{fl['stat_b']:.1f}") + mac("BenchGravAdwr", f"{fl['stat_a']:.1f}")
    out += mac("BenchSimilar", "meets" if fl["similar"] else "does not meet")
    (GENERATED / "adwr_revision10_numbers.tex").write_text(out)

    pd.set_option("display.width", 200)
    print("input notes:", notes[:10], len(notes))
    print("sector run\n", c.round(2).to_string())
    print("zone run\n", cz.round(2).to_string())
    print("ADWR without double count\n", old.round(2).to_string())
    print(g.round(2).to_string())
    print(lev.round(3).to_string())
    print(lv.round(3).to_string(), fl)


if __name__ == "__main__":
    main()
