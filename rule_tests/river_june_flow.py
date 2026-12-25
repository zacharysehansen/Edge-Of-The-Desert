"""Does June flow at Cortaro Road, minus what soaks in, predict the flow that reaches Trico Road?

The rule and pass mark are in DESIGN_NOTES.md, "June flow in the river", written before the run.
Run from the repo root: python -m rule_tests.river_june_flow
"""
import numpy as np
import pandas as pd

GAGES = {"09486500": "cortaro", "09486520": "trico"}


def june_medians() -> pd.DataFrame:
    rows, header = [], []
    for line in open("data/raw/v5/usgs_streamflow/dv.rdb"):
        q = line.rstrip("\n").split("\t")
        if q[0] == "agency_cd":
            header = q
        elif q[0] == "USGS" and q[1] in GAGES and q[2][5:7] == "06":
            flows = [q[i] for i, h in enumerate(header) if h.endswith("_00060_00003") and i < len(q) and q[i]]
            if len(flows) > 1:
                raise ValueError(f"two flows for one day: {line}")
            rows.append((GAGES[q[1]], q[2], flows[0] if flows else None))
    d = pd.DataFrame(rows, columns=["gage", "day", "cfs"])
    if d.duplicated(["gage", "day"]).any():
        raise ValueError("repeated days")
    d["cfs"] = pd.to_numeric(d.cfs, errors="raise")
    d["year"] = d.day.str[:4].astype(int)
    g = d.groupby(["year", "gage"]).cfs.agg(["median", "count"]).unstack()
    full = (g["count"] == 30).all(axis=1)
    print("years with a gage", len(g), "with 30 days at both", int(full.sum()), "blank days", int(d.cfs.isna().sum()))
    return g["median"][full].loc[1990:2025]


def main() -> None:
    q = june_medians()
    early, late = q.loc[:2007], q.loc[2008:]
    rule = lambda d, soak: np.maximum(d.cortaro - soak, 0)  # noqa: E731
    options = np.arange(0, 80, 0.5)
    soak = options[np.argmin([((rule(early, s) - early.trico) ** 2).sum() for s in options])]
    e_rule = ((rule(late, soak) - late.trico) ** 2).values
    e_mean = ((early.trico.mean() - late.trico) ** 2).values
    rng = np.random.default_rng(0)
    cut = [1 - e_rule[i].sum() / e_mean[i].sum() for i in (rng.integers(0, len(late), len(late)) for _ in range(5000))]
    low, high = np.percentile(cut, [2.5, 97.5])
    print(q.assign(soaked=q.cortaro - q.trico, rule=rule(q, soak)).round(1).to_string())
    print(f"built on {len(early)} years, checked on {len(late)}; soaks in {soak} cfs; average {early.trico.mean():.1f}")
    print(f"error cut {1 - e_rule.sum() / e_mean.sum():+.0%} ({low:+.0%} to {high:+.0%}) -> {'PASS' if low > 0 else 'FAIL'}")


if __name__ == "__main__":
    main()
