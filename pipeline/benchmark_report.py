"""Benchmark of the tested budget against ADWR's groundwater model.

Run with  python -m pipeline.benchmark_report  (after validation_report and
adwr_model_report). Rule fixed in the methodology ("Benchmark against ADWR's
model, added after the test", commit b215ce2) before this was run.

- Shared target: per zone and test year, the median measured yearly change of
  the wells inside ADWR's active area (adwr_model_levels.csv observed_ft).
- Budget: its zone's yearly change (validation_levels.csv budget_ft), the
  budget as tested. ADWR: median simulated change at the same wells.
- Error: RMSE of yearly change 2011 to 2024 on the years both have.
- Similar if: each of the three zones has budget RMSE <= 1.10 x ADWR RMSE;
  same pass/fail on criteria 2 (on the shared series), 3 and 4; and the budget's
  gravity statistic is within 10 percent of ADWR's.

Writes publication/generated/benchmark.csv and benchmark_numbers.tex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from pipeline import budget as B, validation as V
from pipeline.paths import GENERATED

RMSE_RATIO = 1.10
GRAV_TOL = 0.10


def compare(bud: pd.DataFrame, gb: pd.DataFrame, lb: pd.DataFrame, prefix: str = "adwr_model"):
    """Apply the benchmark rule. bud: zone, year, budget_ft (yearly change as
    scored); gb: budget gravity table with z; lb: budget lever table with correct.
    prefix names the ADWR run's tables (adwr_revised4 for the run without the
    double count)."""
    adwr = pd.read_csv(GENERATED / f"{prefix}_levels.csv")
    a = adwr[adwr.year.between(*V.TEST)]
    b = bud[bud.year.between(*V.TEST)][["zone", "year", "budget_ft"]]
    t = a.merge(b, on=["zone", "year"])
    rows = []
    for z in B.ZONES:
        s = t[t.zone == z]
        o = s.observed_ft.values
        rows.append({"zone": z, "years": len(s),
                     "rmse_budget": float(np.sqrt(np.mean((s.budget_ft.values - o) ** 2))),
                     "rmse_adwr": float(np.sqrt(np.mean((s.simulated_ft.values - o) ** 2))),
                     "observed_total_ft": o.sum(), "budget_total_ft": s.budget_ft.sum(),
                     "adwr_total_ft": s.simulated_ft.sum()})
    lv = pd.DataFrame(rows)
    lv["ratio"] = lv.rmse_budget / lv.rmse_adwr
    lv["within"] = lv.ratio <= RMSE_RATIO
    sign = lambda x: np.sign(x)  # noqa: E731
    c2_b = bool((sign(lv.budget_total_ft) == sign(lv.observed_total_ft)).all())
    c2_a = bool((sign(lv.adwr_total_ft) == sign(lv.observed_total_ft)).all())

    ga = pd.read_csv(GENERATED / f"{prefix}_gravity.csv")
    gb, ga = gb[gb.network == "tucson"], ga[ga.network == "tucson"]
    stat_b, stat_a = float((gb.z ** 2).sum()), float((ga.z ** 2).sum())
    cut = float(chi2.ppf(V.CHI2_LEVEL, len(ga)))
    c3_b, c3_a = stat_b <= cut, stat_a <= cut
    grav_ok = abs(stat_b - stat_a) <= GRAV_TOL * stat_a

    la = pd.read_csv(GENERATED / f"{prefix}_levers.csv")
    c4_b, c4_a = bool(lb.correct.all()), bool(la.correct.all())

    same = (c2_b == c2_a) and (c3_b == c3_a) and (c4_b == c4_a)
    similar = bool(lv.within.all()) and same and grav_ok
    flags = dict(c2_b=c2_b, c2_a=c2_a, c3_b=c3_b, c3_a=c3_a, c4_b=c4_b, c4_a=c4_a,
                 stat_b=stat_b, stat_a=stat_a, grav_ok=grav_ok, same=same, similar=similar)
    return lv, flags


def main():
    lv, f = compare(pd.read_csv(GENERATED / "validation_levels.csv"),
                    pd.read_csv(GENERATED / "validation_gravity.csv"),
                    pd.read_csv(GENERATED / "validation_levers.csv"))
    c2_b, c2_a, c3_b, c3_a, c4_b, c4_a = (f[k] for k in ("c2_b", "c2_a", "c3_b", "c3_a",
                                                         "c4_b", "c4_a"))
    stat_b, stat_a, grav_ok, same, similar = (f[k] for k in ("stat_b", "stat_a", "grav_ok",
                                                             "same", "similar"))
    lv.to_csv(GENERATED / "benchmark.csv", index=False, float_format="%.3f")
    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731

    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    out = "% Written by pipeline/benchmark_report.py. Do not edit.\n"
    for _, r in lv.iterrows():
        tag = r.zone.capitalize()
        out += mac(f"Bench{tag}Budget", f"{r.rmse_budget:.2f}")
        out += mac(f"Bench{tag}Adwr", f"{r.rmse_adwr:.2f}")
        out += mac(f"Bench{tag}Ratio", f"{100 * (r.ratio - 1):+.0f}")
        out += mac(f"Bench{tag}Within", "yes" if r.within else "no")
        out += mac(f"Bench{tag}Years", int(r.years))
        out += mac(f"Bench{tag}Obs", f"{r.observed_total_ft:+.1f}")
        out += mac(f"Bench{tag}BudgetTotal", f"{r.budget_total_ft:+.1f}")
        out += mac(f"Bench{tag}AdwrTotal", f"{r.adwr_total_ft:+.1f}")
    out += mac("BenchCTwoBudget", pf(c2_b)) + mac("BenchCTwoAdwr", pf(c2_a))
    out += mac("BenchCThreeBudget", pf(c3_b)) + mac("BenchCThreeAdwr", pf(c3_a))
    out += mac("BenchCFourBudget", pf(c4_b)) + mac("BenchCFourAdwr", pf(c4_a))
    out += mac("BenchGravBudget", f"{stat_b:.1f}") + mac("BenchGravAdwr", f"{stat_a:.1f}")
    out += mac("BenchGravDiffPct", f"{100 * (stat_b / stat_a - 1):+.0f}")
    out += mac("BenchGravWithin", "yes" if grav_ok else "no")
    out += mac("BenchSameCriteria", "yes" if same else "no")
    out += mac("BenchSimilar", "MEETS" if similar else "DOES NOT MEET")
    (GENERATED / "benchmark_numbers.tex").write_text(out)
    pd.set_option("display.width", 200)
    print(lv.round(3).to_string())
    print(out)


if __name__ == "__main__":
    main()
