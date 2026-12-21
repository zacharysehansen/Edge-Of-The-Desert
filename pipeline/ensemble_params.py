"""Parameter ranges of the two zone stand in: a moving block bootstrap of its calibration (ticket 19).

Rule: methodology, "Ensemble and headlines, fixed before running (December 21, 2026)",
commit abbeeed. The 26 calibration years 1985 to 2010 are cut into every run of 3
consecutive years; each replicate draws 9 blocks with replacement, keeps the first
26 years, and refits from the fitted parameters. 50 replicates, seed 19. Each
replicate is run 1940 to 2024 for its own end of 2024 state and 2020 to 2024 mean.

    python -m pipeline.ensemble_params      # writes engine/ensemble_params.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline import budget as B, budget2 as b2

OUT = Path(__file__).resolve().parents[1] / "engine" / "ensemble_params.json"
REPLICATES, BLOCK, SEED = 50, 3, 19
BASE_YEARS = (2020, 2024)


def draws(cal_years: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Count of each calibration year in one replicate."""
    n = len(cal_years)
    starts = np.arange(n - BLOCK + 1)
    blocks = rng.choice(starts, size=int(np.ceil(n / BLOCK)), replace=True)
    picked = np.concatenate([np.arange(s, s + BLOCK) for s in blocks])[:n]
    return np.bincount(picked, minlength=n)


def state(f, p) -> dict:
    """End of 2024 state and 2020 to 2024 mean of one parameter set."""
    r = b2.run(f["area"], p, f["net2"], f["years"])
    yrs = f["years"]
    h_end = r["H"][yrs == 2024][0]
    h_ref = r["H"][(yrs >= BASE_YEARS[0]) & (yrs <= BASE_YEARS[1])].mean(axis=0)
    return {"h_end_2024": h_end.tolist(), "h_ref": h_ref.tolist()}


def main() -> None:
    f = b2.fit()
    eng = json.loads((OUT.parent / "groundwater_data.json").read_text())
    st = state(f, f["p"])
    assert np.allclose(st["h_end_2024"], eng["h_end_2024"], atol=1e-3), (st, eng["h_end_2024"])
    yrs = f["years"]
    cal = (yrs >= B.CAL[0]) & (yrs <= B.CAL[1])
    rng = np.random.default_rng(SEED)
    sets = []
    for i in range(REPLICATES):
        count = np.zeros(len(yrs))
        count[cal] = draws(yrs[cal], rng)
        p, cost = b2.refit(f["setup"], f["p"], count)
        sets.append({"params": dict(zip(b2.NAMES, p.tolist())), "cost": cost} | state(f, p))
        print(i, np.round(p, 4).tolist())
    P = np.array([[s["params"][n] for n in b2.NAMES] for s in sets])
    summary = {n: {"p10": float(np.percentile(P[:, j], 10)), "median": float(np.median(P[:, j])),
                   "p90": float(np.percentile(P[:, j], 90)), "fitted": float(f["p"][j])}
               for j, n in enumerate(b2.NAMES)}
    OUT.write_text(json.dumps({"source": "pipeline/ensemble_params.py, rule commit abbeeed",
                               "replicates": REPLICATES, "block_years": BLOCK, "seed": SEED,
                               "summary": summary, "sets": sets}, indent=1))
    for n, v in summary.items():
        print(f"{n:16s} {v['p10']:12.4g} {v['median']:12.4g} {v['p90']:12.4g}  fitted {v['fitted']:.4g}")


if __name__ == "__main__":
    main()
