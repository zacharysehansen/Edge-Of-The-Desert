"""Does wastewater in a desert river grow with the town? (river revision)

The engine's river grows the northwest release in proportion to the town's
population, which gives the population scenarios their added flow.

RULE, fixed 2026-12-11 before any Las Vegas Wash flow was read. Tucson's plant
discharge for 1989 to 2008 had been plotted against the river gages (results,
"Effluent discharge and a double count") but never against population.

Data. Las Vegas Wash below Lake Las Vegas (USGS 09419800), which carries the
Las Vegas valley's treated wastewater to Lake Mead, in acre feet per water year
(October to September), complete water years only (at least 360 days), 1990 to
2024. Tucson's two plants, Ina Road and Roger Road, discharge per model year
(November to October, ADWR, pipeline/effluent.py), 1990 to 2008. County
population on July 1 (Census estimates through FRED, NVCLAR3POP and
AZPIMA9POP) of the year the water year ends.

Model. Flow changes in proportion to population. Against: flow stays the same.

Marks, for each place, read once.
  1. Over every pair of years five apart, the error (rms of the log ratio) of
     the population ratio is below that of no change.
  2. The slope of log flow on log population lies between 0.5 and 1.5, and
     resampling blocks of five years, its 95 percent interval excludes zero.
Las Vegas is the test. Tucson's plants are reported beside it as the town's
own record, whose discharge was seen before.

    python -I pipeline/wastewater_flow.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data/raw/v5/wastewater"
CFS_DAY_AF = 86400 / 43560


def population(series: str) -> pd.Series:
    d = pd.read_csv(RAW / f"{series}.csv")
    return pd.Series(d.iloc[:, 1].values * 1000.0, index=pd.to_datetime(d.iloc[:, 0]).dt.year)


def las_vegas_wash() -> pd.Series:
    d = pd.read_csv(RAW / "lvw_dv.rdb", sep="\t", comment="#", dtype=str).iloc[1:]
    d = d[d.site_no == "09419800"]
    col = [c for c in d.columns if c.endswith("_00060_00003")][0]
    d = pd.DataFrame({"date": pd.to_datetime(d.datetime), "cfs": pd.to_numeric(d[col], errors="coerce")}).dropna()
    d["wy"] = d.date.dt.year + (d.date.dt.month >= 10).astype(int)
    g = d.groupby("wy").cfs.agg(["sum", "count"])
    return (g["sum"] * CFS_DAY_AF)[g["count"] >= 360]


def tucson_plants() -> pd.Series:
    from pipeline import effluent as ef, fetch
    return ef.annual(ef.read_daily(fetch.adwr_effluent())).plants


def score(flow: pd.Series, pop: pd.Series, years: range, seed: int = 20261211) -> dict:
    y = flow.reindex(years).dropna()
    p = pop.reindex(y.index)
    pairs = [(t, t - 5) for t in y.index if t - 5 in y.index]
    obs = np.array([np.log(y[a] / y[b]) for a, b in pairs])
    pred = np.array([np.log(p[a] / p[b]) for a, b in pairs])
    rm, rn = float(np.sqrt(np.mean((obs - pred) ** 2))), float(np.sqrt(np.mean(obs ** 2)))
    lx, ly = np.log(p.values), np.log(y.values)
    b = float(np.polyfit(lx, ly, 1)[0])
    rng = np.random.default_rng(seed)
    n, k = len(y), 5
    boot = []
    for _ in range(4000):
        starts = rng.integers(0, n - k + 1, int(np.ceil(n / k)))
        i = np.concatenate([np.arange(s, s + k) for s in starts])[:n]
        boot.append(np.polyfit(lx[i], ly[i], 1)[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ok = (rm < rn, 0.5 <= b <= 1.5 and lo > 0)
    return {"years": len(y), "first": int(y.index.min()), "last": int(y.index.max()), "pairs": len(pairs),
            "error": rm, "error_none": rn, "slope": b, "slope_lo": float(lo), "slope_hi": float(hi),
            "flow_first": float(y.iloc[0]), "flow_last": float(y.iloc[-1]),
            "pop_first": float(p.iloc[0]), "pop_last": float(p.iloc[-1]), "passes": all(ok), "marks": ok}


def check() -> dict:
    out = {"las_vegas": score(las_vegas_wash(), population("NVCLAR3POP"), range(1990, 2025)),
           "tucson": score(tucson_plants(), population("AZPIMA9POP"), range(1990, 2009))}
    for k, r in out.items():
        print(f"{k}: {r['years']} years {r['first']}-{r['last']}, flow {r['flow_first']:,.0f} -> {r['flow_last']:,.0f} AF, "
              f"people {r['pop_first']:,.0f} -> {r['pop_last']:,.0f}")
        print(f"  1 five year changes, error {r['error']:.3f} vs no change {r['error_none']:.3f} {r['marks'][0]}")
        print(f"  2 slope {r['slope']:.2f} (95% {r['slope_lo']:.2f} to {r['slope_hi']:.2f}) {r['marks'][1]}")
        print("  PASS" if r["passes"] else "  FAIL")
    return out


if __name__ == "__main__":
    check()
