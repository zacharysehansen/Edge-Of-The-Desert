"""Large fire output, test on 2011 to 2024 (ticket 26). Run with  python -m pipeline.large_fire_test

RULE, fixed before any fire after 2010 is read (2026-12-21).

Model. The monthly model (M) of pipeline/large_fire_check.py with winter rain
left out, because its slope there was under twice its standard error (the
slope rule used for every v5 fire model): the monthly count of large fires
(MTBS, Wildfire and Wildland Fire Use, centre within 100 km of Tucson) is
quasi Poisson with a log link, a constant for each calendar month (November to
February pooled) and one slope on that month's mean daily maximum temperature
less its 1984 to 2010 mean for that calendar month (PRISM, the three zones
weighted by area). Fitted on 1984 to 2010 only, and frozen.

Test years 2011 to 2024. PRISM in hand ends in December 2024, so 2025 has no
observed weather and is not scored; its fires are not read.

Baseline. The 1984 to 2010 mean count for each calendar month (same pooling),
the forecast a model with season alone would make.

Score. Summed Poisson deviance of the monthly counts over the 168 test
months. The output PASSES if the model's deviance is lower than the
baseline's. Reported as checks, not the test: the same on yearly totals
(model and baseline summed over each year's months), the model's and the
baseline's 2011 to 2024 total against the observed, and the deviance on
April to July only.

If it passes, the engine's wildfire card gets the large fire output, driven
by each climate run's monthly maximum temperature (LOCA2, shifted per month
and zone so 1985 to 2014 matches PRISM, the futures' own correction). If it
fails, the card keeps the current output and the result is reported.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import large_fire_check as C

TRAIN = (1984, 2010)
TEST = (2011, 2024)


def all_fires() -> pd.DataFrame:
    keep = C.YEARS
    C.YEARS = (TRAIN[0], TEST[1])
    try:
        return C.fires()
    finally:
        C.YEARS = keep


def design(c: pd.DataFrame, ref: pd.Series) -> tuple[np.ndarray, list]:
    tan = c.tmax.values - c.month.map(ref).values
    g = np.where(c.month.isin([11, 12, 1, 2]), 0, c.month)
    groups = [0, 3, 4, 5, 6, 7, 8, 9, 10]
    D = np.array([[1.0 if x == gg else 0.0 for gg in groups] for x in g])
    return np.c_[D, tan], groups


def deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-12)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.sum(t - (y - mu)))


def fit():
    c = C.climate()
    ref = c[c.year.between(*TRAIN)].groupby("month").tmax.mean()
    return c, ref


def main() -> dict:
    c, ref = fit()
    f = all_fires()
    per_year = f.groupby("year").size().reindex(range(TRAIN[0], TEST[1] + 1), fill_value=0)
    cnt = f.groupby(["year", "month"]).size()
    c = c[c.year.between(TRAIN[0], TEST[1])].copy()
    c["n"] = [float(cnt.get((y, m), 0)) for y, m in zip(c.year, c.month)]
    X, groups = design(c, ref)
    tr, te = c.year.between(*TRAIN).values, c.year.between(*TEST).values
    if te.sum() != 168:
        raise ValueError(f"test months {te.sum()}, expected 168")
    b, se, disp = C.irls(X[tr], c.n.values[tr])
    mu_m = np.exp(X @ b)
    g = np.where(c.month.isin([11, 12, 1, 2]), 0, c.month)
    base_rate = pd.Series(c.n.values[tr]).groupby(g[tr]).mean()
    mu_b = pd.Series(g).map(base_rate).values
    y = c.n.values
    t = c[te].assign(mm=mu_m[te], mb=mu_b[te])
    yr = t.groupby("year")[["n", "mm", "mb"]].sum()
    fs = t.month.between(4, 7)
    out = {
        "fires_by_group": {"train_1984_2010": int(per_year.loc[slice(*TRAIN)].sum()),
                           "test_2011_2024": int(per_year.loc[slice(*TEST)].sum())},
        "fires_per_year": {int(k): int(v) for k, v in per_year.items()},
        "heat_slope": [b[-1], se[-1]], "dispersion": disp,
        "season_per_month": {("Nov-Feb" if gg == 0 else int(gg)): float(np.exp(b[i])) for i, gg in enumerate(groups)},
        "deviance_model": deviance(y[te], mu_m[te]), "deviance_baseline": deviance(y[te], mu_b[te]),
        "check_yearly_deviance_model": deviance(yr.n.values, yr.mm.values),
        "check_yearly_deviance_baseline": deviance(yr.n.values, yr.mb.values),
        "check_total_observed": float(yr.n.sum()), "check_total_model": float(yr.mm.sum()),
        "check_total_baseline": float(yr.mb.sum()),
        "check_aprjul_deviance_model": deviance(t.n[fs].values, t.mm[fs].values),
        "check_aprjul_deviance_baseline": deviance(t.n[fs].values, t.mb[fs].values),
        "test_years": {int(k): [int(r.n), round(r.mm, 2), round(r.mb, 2)] for k, r in yr.iterrows()},
        "coef": b.tolist(), "groups": groups, "tmax_ref": {int(k): float(v) for k, v in ref.items()},
    }
    out["passes"] = out["deviance_model"] < out["deviance_baseline"]
    out = json.loads(json.dumps(out, default=float))
    C.ROOT.joinpath("publication/generated/large_fire_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("coef", "tmax_ref", "groups")}, indent=1))
    return out


if __name__ == "__main__":
    main()
