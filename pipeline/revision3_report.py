"""Third budget revision: channel recharge delayed in the recharge and urban zones.

Run with  python -m pipeline.revision3_report  (after validation_report and
benchmark_report). Fixed before fitting in the publication (results, "Third
revision with delayed channel recharge", commit 1b73f74). Built after the test.

- Channel recharge counted in year t in the recharge and urban zones is
  (1 - a) * sum_k a**k * R(t - k), by the recursion E_t = (1 - a) R_t + a E_{t-1}
  from E_1940 = R_1940. The river zone is unchanged.
- For each a in A_GRID the tested budget's twelve parameters are calibrated on
  1985 to 2010 against the same median well series; the a with the lowest cost
  is kept (a = 0 is the tested budget).
- Scored on 2011 to 2024 with the four criteria and with the benchmark rule
  against ADWR's model. It helps only if it meets the benchmark rule.

Writes publication/generated/revision3_profile.csv, revision3_levels.csv,
revision3_benchmark.csv and revision3_numbers.tex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import benchmark_report as br_, budget as B, validation as V
from pipeline import validation_report as vr
from pipeline.paths import GENERATED

A_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
LAG_ZONES = ("recharge", "urban")


def delay(inputs: pd.DataFrame, a: float) -> pd.DataFrame:
    if a == 0:
        return inputs
    m = inputs.zone.isin(LAG_ZONES) & (inputs.term == "recharge_channel")
    keep, ch = inputs[~m], inputs[m]
    rows = []
    for z, g in ch.groupby("zone"):
        r = g.groupby("year").af.sum().sort_index()
        e, prev = [], None
        for v in r.values:
            prev = v if prev is None else (1 - a) * v + a * prev
            e.append(prev)
        rows.append(pd.DataFrame({"year": r.index, "zone": z, "term": "recharge_channel",
                                  "af": e, "source": f"delayed a={a}"}))
    return pd.concat([keep] + rows, ignore_index=True)


def main():
    b, test_inputs, inputs, grav = vr.build()
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    fits, prof = {}, []
    for a in A_GRID:
        full = delay(inputs, a)
        cal = full[full.year <= B.CAL[1]]
        s = B.setup_from_inputs(cal, b["area_km2"], b["flows"], b["zh"], b["sy"], b["weights"])
        p, info = B.calibrate(s, b["levels"], sy0)
        fits[a] = (s, p, info, full)
        on_bound = sum(np.isclose(v, lo) or np.isclose(v, hi)
                       for v, lo, hi in zip(info["x"], info["lo"], info["hi"]))
        prof.append({"a": a, "mean_delay_years": a / (1 - a), "cost": info["cost"],
                     "params_on_bound": int(on_bound)})
        print(f"a={a}: cost {info['cost']:.3f}")
    prof = pd.DataFrame(prof)
    # for the record only, never used to choose a: the benchmark's urban error
    # in the test years for every a in the grid
    shared = pd.read_csv(GENERATED / "adwr_model_levels.csv")
    shared = shared[(shared.zone == "urban") & shared.year.between(*V.TEST)].set_index("year")
    urb = []
    for a in A_GRID:
        s_, p_, _, full_ = fits[a]
        eq = B.observed_equivalent(s_, V.simulate(s_, p_, full_)["dH"])
        sim = pd.Series(eq[:, B.ZONES.index("urban")], index=np.arange(B.CAL[0] - 45, V.TEST[1] + 1))
        e = sim.loc[shared.index].values - shared.observed_ft.values
        urb.append(float(np.sqrt(np.mean(e ** 2))))
    prof["test_urban_rmse_shared_record_only"] = urb
    a_best = float(prof.loc[prof.cost.idxmin(), "a"])
    assert np.isclose(prof.loc[prof.a == 0, "cost"].item(), b["info"]["cost"], rtol=1e-3), \
        "a = 0 should reproduce the tested budget"

    s, p, info, full = fits[a_best]
    bb = dict(s=s, p=p, levels=b["levels"])
    run, res = vr.score(bb, full, grav)
    lt = vr.levels_table(s, run, b["levels"])
    c1 = res["c1"].set_index("zone")
    c2 = res["c2"].set_index("zone")
    lv, f = br_.compare(lt, res["c3"], res["c4"])

    # calibration fit by zone (same statistic as the tested budget)
    from pipeline import budget_report as brep
    fit_new, _ = brep.fit_stats(s, p, b["levels"])
    fit_old, _ = brep.fit_stats(b["s"], b["p"], b["levels"])

    prof.to_csv(GENERATED / "revision3_profile.csv", index=False, float_format="%.4f")
    lt.to_csv(GENERATED / "revision3_levels.csv", index=False, float_format="%.3f")
    lv.to_csv(GENERATED / "revision3_benchmark.csv", index=False, float_format="%.3f")

    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731

    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    out = "% Written by pipeline/revision3_report.py. Do not edit.\n"
    out += mac("RevThreeA", f"{a_best:g}")
    out += mac("RevThreeDelay", f"{a_best / (1 - a_best):.1f}")
    out += mac("RevThreeOnBound", int(prof.loc[prof.a == a_best, "params_on_bound"].item()))
    out += mac("RevThreeCostBest", f"{prof.cost.min():.2f}")
    out += mac("RevThreeCostZero", f"{prof.loc[prof.a == 0, 'cost'].item():.2f}")
    for z in B.ZONES:
        t = z.capitalize()
        out += mac(f"RevThreeCalRmse{t}", f"{fit_new.set_index('zone').loc[z, 'rmse']:.2f}")
        out += mac(f"RevThreeCalRmseOld{t}", f"{fit_old.set_index('zone').loc[z, 'rmse']:.2f}")
    for z in ("recharge", "urban"):
        t = z.capitalize()
        out += mac(f"RevThreeTestRmse{t}", f"{c1.loc[z, 'rmse_budget']:.2f}")
        out += mac(f"RevThreeTestRmsePersist{t}", f"{c1.loc[z, 'rmse_persistence']:.2f}")
    out += mac("RevThreeCriterionOne", pf(res["ok1"]))
    out += mac("RevThreeCriterionTwo", pf(res["ok2"]))
    out += mac("RevThreeCriterionThree", pf(res["ok3"]))
    out += mac("RevThreeCriterionFour", pf(res["ok4"]))
    out += mac("RevThreeGrav", f"{res['stat']:.1f}")
    for z in B.ZONES:
        t = z.capitalize()
        r = lv.set_index("zone").loc[z]
        out += mac(f"RevThreeBench{t}", f"{r.rmse_budget:.2f}")
        out += mac(f"RevThreeBench{t}Ratio", f"{100 * (r.ratio - 1):+.0f}")
        out += mac(f"RevThreeBench{t}Total", f"{r.budget_total_ft:+.1f}")
        out += mac(f"RevThreeObs{t}", f"{c2.loc[z, 'observed_total_ft']:+.1f}" if z in c2.index else "")
    out += mac("RevThreeBenchGravPct", f"{100 * (f['stat_b'] / f['stat_a'] - 1):+.0f}")
    out += mac("RevThreeBenchSame", "yes" if f["same"] else "no")
    out += mac("RevThreeSimilar", "MEETS" if f["similar"] else "DOES NOT MEET")
    pk = prof.loc[prof.cost.idxmax()]
    out += mac("RevThreeCostPeak", f"{pk.cost:.2f}")
    out += mac("RevThreeCostPeakA", f"{pk.a:g}")
    out += mac("RevThreeCostLast", f"{prof.cost.iloc[-1]:.2f}")
    out += mac("RevThreeLastA", f"{prof.a.iloc[-1]:g}")
    out += mac("RevThreeUrbanRecordMinDelay", f"{A_GRID[int(np.argmin(urb))] / (1 - A_GRID[int(np.argmin(urb))]):.0f}")
    out += mac("RevThreeUrbanRecordMin", f"{min(urb):.2f}")
    out += mac("RevThreeUrbanRecordMinA", f"{A_GRID[int(np.argmin(urb))]:g}")
    out += mac("RevThreeUrbanRecordMax", f"{max(urb):.2f}")
    (GENERATED / "revision3_numbers.tex").write_text(out)
    pd.set_option("display.width", 200)
    print(prof.round(3).to_string())
    print(res["c1"].round(3).to_string())
    print(res["c2"].round(3).to_string())
    print(lv.round(3).to_string(), f)
    print(out)


if __name__ == "__main__":
    main()
