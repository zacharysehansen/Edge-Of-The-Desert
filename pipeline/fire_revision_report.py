"""Wildfire revision: a Poisson regression in place of the trees (results, sec:firerev).

Same fires, fire areas, inputs and test as pipeline/fire_report.py. Log link,
log fire area as an offset, a constant per city and shared slopes on the log
of winter rain over the city's 1992 to 2024 mean, vapor pressure deficit less
the city's mean and the log of housing next to wildland. El Paso is left out.
A slope is kept only with the physical sign and at least twice its robust
standard error; failing slopes are dropped and the model refit once. A trend
(constant per city plus one slope on the year) is scored the same way as a
check. Writes engine/fire_data.json, publication/generated/firerev_numbers.tex,
firerev_test.csv and publication/figures/wildfire_revision.pdf.

    python -m pipeline.fire_revision_report   # after pipeline.fire_report's inputs exist
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import fire_report as FR
from pipeline.paths import GENERATED, ROOT

ENGINE_DATA = ROOT / "engine" / "fire_data.json"
CITIES = [c for c in FR.CITY_ORDER if c != "El Paso"]
SLOPES = ["log_rain", "dvpd", "log_housing"]
TREND = ["year_c"]


def poisson(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Poisson regression by iteratively reweighted least squares; coefficients and HC1 robust covariance."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b + offset
        mu = np.exp(eta)
        z = eta - offset + (y - mu) / mu
        W = mu
        nb = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        if np.max(np.abs(nb - b)) < 1e-10:
            b = nb
            break
        b = nb
    mu = np.exp(X @ b + offset)
    bread = np.linalg.inv(X.T @ (mu[:, None] * X))
    meat = X.T @ (((y - mu) ** 2)[:, None] * X)
    n, k = X.shape
    return b, bread @ meat @ bread * n / (n - k)


def prepare() -> pd.DataFrame:
    t = FR.table()
    t = t[t.city.isin(CITIES)].dropna(subset=FR.FEATURES).copy()
    m = t.groupby("city")[["rain_winter_in", "vpd_kpa"]].transform("mean")
    t["log_rain"] = np.log(t.rain_winter_in / m.rain_winter_in)
    t["dvpd"] = t.vpd_kpa - m.vpd_kpa
    t["log_housing"] = np.log(t.housing)
    t["year_c"] = t.year - 2008
    t["offset"] = np.log(t.km2 / FR.PER_KM2)
    return t.reset_index(drop=True)


def design(t: pd.DataFrame, slopes: list[str], cities: list[str]) -> np.ndarray:
    d = np.column_stack([(t.city == c).astype(float) for c in cities])
    return np.column_stack([d] + [t[s].values for s in slopes]) if slopes else d


def fit(t: pd.DataFrame, slopes: list[str]) -> tuple[dict, dict, dict]:
    cities = sorted(t.city.unique())
    b, V = poisson(design(t, slopes, cities), t.fires.values, t.offset.values)
    k = len(cities)
    const = dict(zip(cities, b[:k]))
    beta = dict(zip(slopes, b[k:]))
    se = dict(zip(slopes, np.sqrt(np.diag(V))[k:]))
    return const, beta, se


def loco(t: pd.DataFrame, slopes: list[str]) -> pd.DataFrame:
    rows = []
    for city in CITIES:
        _, beta, _ = fit(t[t.city != city], slopes)
        g = t[t.city == city].sort_values("year")
        xb = sum(beta[s] * g[s].values for s in slopes) if slopes else np.zeros(len(g))
        # the left out city's constant: its predicted fires over the record add up to its counted fires
        c = np.log(g.fires.sum() / np.exp(xb + g.offset.values).sum())
        pred = pd.Series(np.exp(c + xb), index=g.year.values)  # rate per 1,000 km2 (offset in 1,000 km2)
        obs = pd.Series(g.rate.values, index=g.year.values)
        for y in obs.index:
            if y - 1 in obs.index:
                rows.append({"city": city, "year": y, "obs_change": obs[y] - obs[y - 1],
                             "pred_change": pred[y] - pred[y - 1], "obs": obs[y], "pred": pred[y]})
    return pd.DataFrame(rows)


def score(r: pd.DataFrame) -> pd.DataFrame:
    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))
    out = []
    for city, g in [(c, r[r.city == c]) for c in CITIES] + [("All", r)]:
        mo, nc = rmse(g.obs_change - g.pred_change), rmse(g.obs_change)
        out.append({"city": city, "n": len(g), "rmse_model": mo, "rmse_no_change": nc, "beats": mo < nc})
    return pd.DataFrame(out)


def main() -> None:
    t = prepare()
    _, beta0, se0 = fit(t, SLOPES)
    kept = [s for s in SLOPES if beta0[s] > 0 and beta0[s] >= 2 * se0[s]]
    const, beta, se = fit(t, kept)
    r = loco(t, kept)
    s = score(r)
    trend_s = score(loco(t, TREND))
    _, tb, tse = fit(t, TREND)

    full = FR.table()
    tuc = full[full.city == "Tucson"].dropna(subset=FR.FEATURES).set_index("year")
    b = tuc.loc[FR.BASE_YEARS[0]:FR.BASE_YEARS[1]]
    base = {k: float(b[k].mean()) for k in FR.FEATURES}
    fires0 = float(b.fires.mean())
    grass = float(pd.read_csv(FR.F.GRASS_CSV).grass_km2.mean())
    buffel0 = float(np.mean([FR.buffel_km2(y) for y in range(FR.BASE_YEARS[0], FR.BASE_YEARS[1] + 1)]))
    slopes = {"rain_winter_in": beta.get("log_rain", 0.0), "vpd_kpa": beta.get("dvpd", 0.0),
              "housing": beta.get("log_housing", 0.0)}

    def ratio(x):
        return float(np.exp(slopes["rain_winter_in"] * np.log(x["rain_winter_in"] / base["rain_winter_in"])
                            + slopes["vpd_kpa"] * (x["vpd_kpa"] - base["vpd_kpa"])
                            + slopes["housing"] * np.log(x["housing"] / base["housing"])))

    def term(year):
        return (grass + FR.buffel_km2(year)) / (grass + buffel0)

    hist = tuc.copy()
    hist["expected"] = [fires0 * ratio(row) * term(y) for y, row in hist.iterrows()]
    hist = hist.reset_index()
    cuts = [float(x) for x in np.quantile(hist.expected, [1 / 3, 2 / 3])]
    dem = json.loads((ROOT / "engine" / "demand_data.json").read_text())
    data = {
        "_doc": "Wildfire revision, Poisson regression (pipeline/fire_revision_report.py). Expected fires of at least "
                "10 acres a year in Tucson's fire area = fires0 * exp(slopes * change from base_inputs) * buffelgrass "
                "term; winter rain and housing enter as logarithms, vapor pressure deficit (kPa) as a difference.",
        "base_inputs": base, "base_temp_c": float(b.temp_c.mean()), "fires0": fires0, "km2": float(tuc.km2.iloc[0]),
        "suburb0": dem["population0"] * dem["mix"]["suburb"], "slopes": slopes,
        "grass_km2": grass, "buffel": {"km2_2018": FR.BUFFEL_2018, "rate": FR.buffel_rate(), "start": FR.BUFFEL_START,
                                       "hold_after": FR.BUFFEL_START + FR.BUFFEL_YEARS, "base_km2": buffel0},
        "cuts": cuts,
    }
    ENGINE_DATA.write_text(json.dumps(data) + "\n")
    s.assign(trend_rmse=list(trend_s.rmse_model)).to_csv(GENERATED / "firerev_test.csv", index=False)
    FR.figure(t, r, hist, cuts, name="wildfire_revision")

    def mac(n, v):
        return f"\\newcommand{{\\FireRev{n}}}{{{v}}}\n"

    beaten = int(s[s.city != "All"].beats.sum())
    passes = beaten >= 4 and bool(s[s.city == "All"].beats.iloc[0])
    o = "% Written by pipeline/fire_revision_report.py. Do not edit.\n"
    o += mac("Rows", len(t)) + mac("Changes", len(r)) + mac("CitiesBeaten", beaten)
    o += mac("Passes", "passes" if passes else "fails")
    names = {"log_rain": "Rain", "dvpd": "Vpd", "log_housing": "Housing"}
    for k in SLOPES:
        o += mac(f"{names[k]}First", f"{beta0[k]:.2f}") + mac(f"{names[k]}FirstSe", f"{se0[k]:.2f}")
        o += mac(f"{names[k]}Kept", "kept" if k in kept else "dropped")
        o += mac(f"{names[k]}", f"{beta.get(k, 0.0):.2f}") + mac(f"{names[k]}Se", f"{se.get(k, float('nan')):.2f}")
    o += mac("TrendSlope", f"{100 * (np.exp(tb['year_c']) - 1):+.1f}") + mac("TrendSe", f"{100 * tse['year_c']:.1f}")
    for _, x in s.iterrows():
        k = FR.NAMES[x.city]
        o += mac(f"{k}Model", f"{x.rmse_model:.2f}") + mac(f"{k}NoChange", f"{x.rmse_no_change:.2f}")
    for _, x in trend_s.iterrows():
        o += mac(f"{FR.NAMES[x.city]}Trend", f"{x.rmse_model:.2f}")
    o += mac("TrendCitiesBeaten", int(trend_s[trend_s.city != "All"].beats.sum()))
    o += mac("CutLow", f"{cuts[0]:.1f}") + mac("CutHigh", f"{cuts[1]:.1f}")
    o += mac("ExpMin", f"{hist.expected.min():.1f}") + mac("ExpMax", f"{hist.expected.max():.1f}")
    o += mac("WinterHalf", f"{100 * (0.5 ** slopes['rain_winter_in'] - 1):+.0f}")
    o += mac("WinterDouble", f"{100 * (2.0 ** slopes['rain_winter_in'] - 1):+.0f}")
    o += mac("BuffelTermMax", f"{term(2048):.3f}")
    (GENERATED / "firerev_numbers.tex").write_text(o)
    print("first fit", {k: (round(beta0[k], 3), round(se0[k], 3)) for k in SLOPES}, "kept", kept)
    print("final", beta, se)
    print(s.to_string())
    print("trend", trend_s.to_string(), tb, tse)
    print(hist[["year", "fires", "expected"]].to_string(), cuts)


if __name__ == "__main__":
    main()
