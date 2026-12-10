"""Second wildfire revision: Energy Release Component and a negative binomial (results, sec:firerevtwo).

Same fires, fire areas, five cities, slope rule and test as the first revision
(pipeline/fire_revision_report.py). Vapor pressure deficit is replaced by the
April to July mean gridMET Energy Release Component less the city's mean, and
the Poisson regression by a negative binomial (variance mu + alpha mu^2) with
alpha fitted by maximum likelihood. Fires of at least 100 acres are scored the
same way as a check. Writes engine/fire_data.json (only if it passes),
publication/generated/firerevtwo_numbers.tex and firerevtwo_test.csv.

    python -I pipeline/fire_data.py   # then: python -c "from pipeline import fire_data as F; F.pull_erc()"
    python -m pipeline.fire_revision2_report
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from pipeline import fire_data as F
from pipeline import fire_report as FR
from pipeline import fire_revision_report as R1
from pipeline.paths import GENERATED, ROOT

ENGINE_DATA = ROOT / "engine" / "fire_data.json"
CITIES = R1.CITIES
SLOPES = ["log_rain", "derc", "log_housing"]
NAMES = {"log_rain": "Rain", "derc": "Erc", "log_housing": "Housing"}


def _irls(X, y, off, alpha, b0=None, iters=200):
    b = np.zeros(X.shape[1]) if b0 is None else b0.copy()
    for _ in range(iters):
        eta = X @ b + off
        mu = np.exp(eta)
        w = mu / (1 + alpha * mu)
        z = eta - off + (y - mu) / mu
        nb = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        if np.max(np.abs(nb - b)) < 1e-10:
            return nb
        b = nb
    return b


def _loglik(y, mu, alpha):
    r = 1.0 / alpha
    return float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu))
                        + y * np.log(mu / (r + mu))))


def negbin(X: np.ndarray, y: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Negative binomial (NB2) by maximum likelihood; coefficients, HC1 robust covariance and alpha."""
    def nll(la):
        a = np.exp(la)
        b = _irls(X, y, off, a)
        return -_loglik(y, np.exp(X @ b + off), a)
    la = minimize_scalar(nll, bounds=(-8, 4), method="bounded").x
    alpha = float(np.exp(la))
    b = _irls(X, y, off, alpha)
    mu = np.exp(X @ b + off)
    w = mu / (1 + alpha * mu)
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    score = X * ((y - mu) / (1 + alpha * mu))[:, None]
    n, k = X.shape
    return b, bread @ (score.T @ score) @ bread * n / (n - k), alpha


def prepare(min_acres: float = FR.F.MIN_ACRES) -> pd.DataFrame:
    t = R1.prepare()
    if min_acres > FR.F.MIN_ACRES:
        f = pd.read_csv(F.FIRES_CSV)
        c = f[f.acres >= min_acres].groupby(["city", "year"]).size().rename("n")
        t = t.drop(columns="fires").merge(c.reset_index(), on=["city", "year"], how="left")
        t["fires"] = t.n.fillna(0)
        t["rate"] = t.fires / t.km2 * FR.PER_KM2
    e = pd.read_csv(F.ERC_CSV)
    t = t.merge(e, on=["city", "year"])
    t["derc"] = t.erc - t.groupby("city").erc.transform("mean")
    return t.reset_index(drop=True)


def fit(t: pd.DataFrame, slopes: list[str]) -> tuple[dict, dict, dict, float]:
    cities = sorted(t.city.unique())
    b, V, alpha = negbin(R1.design(t, slopes, cities), t.fires.values.astype(float), t.offset.values)
    k = len(cities)
    return (dict(zip(cities, b[:k])), dict(zip(slopes, b[k:])), dict(zip(slopes, np.sqrt(np.diag(V))[k:])), alpha)


def loco(t: pd.DataFrame, slopes: list[str]) -> pd.DataFrame:
    rows = []
    for city in CITIES:
        _, beta, _, _ = fit(t[t.city != city], slopes)
        g = t[t.city == city].sort_values("year")
        xb = sum(beta[s] * g[s].values for s in slopes) if slopes else np.zeros(len(g))
        c = np.log(max(g.fires.sum(), 1e-9) / np.exp(xb + g.offset.values).sum())
        pred = pd.Series(np.exp(c + xb), index=g.year.values)
        obs = pd.Series(g.rate.values, index=g.year.values)
        for y in obs.index:
            if y - 1 in obs.index:
                rows.append({"city": city, "year": y, "obs_change": obs[y] - obs[y - 1],
                             "pred_change": pred[y] - pred[y - 1], "obs": obs[y], "pred": pred[y]})
    return pd.DataFrame(rows)


def run(t: pd.DataFrame) -> dict:
    _, b0, se0, a0 = fit(t, SLOPES)
    kept = [s for s in SLOPES if b0[s] > 0 and b0[s] >= 2 * se0[s]]
    const, beta, se, alpha = fit(t, kept)
    r = loco(t, kept)
    s = R1.score(r)
    beaten = int(s[s.city != "All"].beats.sum())
    passes = beaten >= 4 and bool(s[s.city == "All"].beats.iloc[0])
    return {"b0": b0, "se0": se0, "kept": kept, "beta": beta, "se": se, "alpha": alpha, "r": r, "s": s,
            "beaten": beaten, "passes": passes}


def main() -> None:
    t = prepare()
    m = run(t)
    big = run(prepare(100.0))

    def mac(n, v):
        return f"\\newcommand{{\\FireRevTwo{n}}}{{{v}}}\n"

    o = "% Written by pipeline/fire_revision2_report.py. Do not edit.\n"
    o += mac("CitiesBeaten", m["beaten"]) + mac("Passes", "passes" if m["passes"] else "fails")
    o += mac("Alpha", f"{m['alpha']:.2f}")
    for k in SLOPES:
        o += mac(f"{NAMES[k]}First", f"{m['b0'][k]:.3f}") + mac(f"{NAMES[k]}FirstSe", f"{m['se0'][k]:.3f}")
        o += mac(f"{NAMES[k]}Kept", "kept" if k in m["kept"] else "dropped")
        o += mac(f"{NAMES[k]}", f"{m['beta'].get(k, 0.0):.3f}")
        o += mac(f"{NAMES[k]}Se", f"{m['se'].get(k, float('nan')):.3f}")
    for _, x in m["s"].iterrows():
        k = FR.NAMES[x.city]
        o += mac(f"{k}Model", f"{x.rmse_model:.2f}") + mac(f"{k}NoChange", f"{x.rmse_no_change:.2f}")
    o += mac("BigCitiesBeaten", big["beaten"]) + mac("BigPasses", "would pass" if big["passes"] else "would fail")
    o += mac("BigFires", int(prepare(100.0).fires.sum()))
    for k in SLOPES:
        o += mac(f"Big{NAMES[k]}First", f"{big['b0'][k]:.3f}") + mac(f"Big{NAMES[k]}FirstSe", f"{big['se0'][k]:.3f}")
    for _, x in big["s"].iterrows():
        k = FR.NAMES[x.city]
        o += mac(f"Big{k}Model", f"{x.rmse_model:.3f}") + mac(f"Big{k}NoChange", f"{x.rmse_no_change:.3f}")
    (GENERATED / "firerevtwo_numbers.tex").write_text(o)
    m["s"].assign(big_model=list(big["s"].rmse_model), big_no_change=list(big["s"].rmse_no_change)).to_csv(
        GENERATED / "firerevtwo_test.csv", index=False)
    for name, x in (("10 acres", m), ("100 acres", big)):
        print(name, "first", {k: (round(x["b0"][k], 3), round(x["se0"][k], 3)) for k in SLOPES},
              "kept", x["kept"], "final", x["beta"], "alpha", round(x["alpha"], 3))
        print(x["s"].to_string())


if __name__ == "__main__":
    main()
