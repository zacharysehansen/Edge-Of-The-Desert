"""Fit the demand model and write what the engine runs from (ticket 12).

Rules are in the methodology ("Demand, fixed before fitting"). Writes
engine/demand_data.json, publication/generated/demand_numbers.tex,
demand_fit.csv, demand_cities.csv and publication/figures/demand.pdf.

    python -m pipeline.demand_report      # after python -m pipeline.demand_data
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline import demand_data as D
from pipeline.paths import FIGURES, GENERATED, ROOT

ENGINE_DATA = ROOT / "engine" / "demand_data.json"
BASE_YEARS = (2020, 2024)
CLIMATE_BASE = (2013, 2032)
PUBLISHED = {"temp": 0.014, "price": -0.4}      # Aggarwal 2012; Dalhuisen 2003 and Espey 1997
PHYSICAL_SIGN = {"temp": 1, "price": -1, "rain": -1}
MIN_YEARS = 10
OEO_LAST, OEO_RATE_FROM = 2060, 2050
START, END = 2026, 2100
DAYS_PER_MONTH = 365.25 / 12


def ols_hc1(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares with standard errors robust to unequal variance (HC1)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    meat = X.T @ (X * (e ** 2)[:, None])
    cov = bread @ meat @ bread * n / (n - k)
    return beta, np.sqrt(np.diag(cov))


def changes(series: pd.DataFrame) -> pd.DataFrame:
    """Year to year changes within each city, consecutive years only."""
    w = {c: D.summer_weather(v["station"]) for c, v in D.CITIES.items()}
    rows = []
    for city, g in series.groupby("city"):
        g = g.drop(columns="city").sort_values("year").set_index("year").join(w[city], how="inner")
        if "price" in g:
            g["lp"] = np.log(g.price)
        g["lq"] = np.log(g.gpcd)
        d = g.diff()
        d = d[(pd.Series(g.index, index=g.index).diff() == 1)]
        d["city"] = city
        rows.append(d.reset_index())
    return pd.concat(rows, ignore_index=True).dropna(subset=["lq", "temp_f", "rain_in"])


def design(d: pd.DataFrame, terms: list[str]) -> tuple[np.ndarray, list[str]]:
    cities = sorted(d.city.unique())
    X = np.column_stack([(d.city == c).astype(float) for c in cities] + [d[t].values for t in terms])
    return X, [f"const {c}" for c in cities] + terms


def fit() -> dict:
    s = D.city_series()
    spans = s.groupby("city").year.agg(["min", "max", "count"])
    used = [c for c, r in spans.iterrows() if r["count"] >= MIN_YEARS and r["max"] - r["min"] + 1 == r["count"]]
    s = s[s.city.isin(used)]
    d = changes(s)
    X, names = design(d, ["temp_f", "rain_in"])
    b, se = ols_hc1(d.lq.values, X)
    out = {"cities": used, "spans": spans.to_dict("index"), "n_weather": len(d),
           "temp": {"fit": b[-2], "se": se[-2]}, "rain": {"fit": b[-1], "se": se[-1]},
           "constants": dict(zip(names[:-2], b[:-2]))}
    pr = D.real_price()
    sp = s.merge(pr, on=["city", "year"], how="inner")
    out["price_cities"] = sorted(sp.city.unique())
    out["price_years"] = (int(sp.year.min()), int(sp.year.max()))
    dp = changes(sp).dropna(subset=["lp"])
    X, names = design(dp, ["temp_f", "rain_in", "lp"])
    b, se = ols_hc1(dp.lq.values, X)
    out["price"] = {"fit": b[-1], "se": se[-1]}
    out["n_price"] = len(dp)
    for k in ("temp", "price", "rain"):
        f = out[k]
        f["passes"] = bool(np.sign(f["fit"]) == PHYSICAL_SIGN[k] and abs(f["fit"]) >= 2 * f["se"])
        f["published"] = PUBLISHED.get(k)
        f["used"] = f["fit"] if f["passes"] else (PUBLISHED.get(k) or 0.0)
    out["panel"] = d
    return out


def classes() -> dict:
    """Use per person of the town's parts in 2020 to 2024, gallons a day."""
    a = D.ama_series()
    t = a[(a.city == "Tucson") & a.year.between(*BASE_YEARS)]
    gpcd0, r0 = t.gpcd.mean(), t.res_gpcd.mean()
    mix = D.housing_mix()
    raw = {k: v / DAYS_PER_MONTH for k, v in D.CLASS_GAL_PER_MONTH.items()}
    scale = r0 / (mix["core"] * raw["core"] + mix["suburb"] * raw["suburb"])
    return {"gpcd0": gpcd0, "res0": r0, "business": gpcd0 - r0, "mix": {k: mix[k] for k in raw},
            "res": {k: v * scale for k, v in raw.items()}, "raw": raw, "scale": scale,
            "population0": t.population.mean(), "floor": D.INDOOR_FLOOR_GPCD}


def growth() -> dict:
    """Business as usual population as a multiple of the 2020 to 2024 mean, by year."""
    p = D.pima_population()
    p0 = np.mean(list(p["estimates"].values()))
    oeo = p["oeo_medium"]
    rate = (oeo[OEO_LAST] / oeo[OEO_RATE_FROM]) ** (1 / (OEO_LAST - OEO_RATE_FROM)) - 1
    g = {}
    for y in range(START, END + 1):
        g[y] = oeo[y] / p0 if y <= OEO_LAST else oeo[OEO_LAST] / p0 * (1 + rate) ** (y - OEO_LAST)
    return {"factor": g, "rate_after_2060": rate, "pima0": p0, "pima_2060": oeo[OEO_LAST]}


def climate_changes() -> dict:
    """Urban zone May to October temperature (F) and rain (inches) less each run's 2013 to 2032 mean."""
    runs = pd.read_csv(GENERATED / "climate_futures_runs.csv")
    corr = pd.read_csv(GENERATED / "climate_futures_correction.csv").set_index(["run", "zone"])
    fut = pd.read_csv(GENERATED / "climate_futures.csv")
    base = runs[(runs.zone == "urban") & runs.model_year.between(*CLIMATE_BASE)].groupby("run")[
        ["summer_tmean", "summer_ppt"]].mean()
    out = {}
    for (f, dr, run), g in fut[fut.zone == "urban"].groupby(["future", "drought", "run"]):
        c = corr.loc[(run, "urban")]
        t0 = base.loc[run, "summer_tmean"] + c.summer_tmean_shift
        p0 = base.loc[run, "summer_ppt"] * c.summer_ppt_ratio
        g = g.set_index("model_year").reindex(range(START, END + 1))
        out.setdefault(f"{f}|{dr}", {})[run] = {
            "dtemp_f": ((g.summer_tmean - t0) * 1.8).round(4).tolist(),
            "drain_in": ((g.summer_ppt - p0) / 25.4).round(4).tolist()}
    return out


def figure(f: dict, usgs: pd.DataFrame) -> None:
    s = D.city_series()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cols = {"Tucson": "#c2410c", "Phoenix": "#7c3aed", "El Paso": "#0f766e", "Albuquerque": "#1d4ed8",
            "Las Vegas": "#6b7280", "Las Cruces": "#a16207"}
    for city, g in s.groupby("city"):
        ax.plot(g.year, g.gpcd, color=cols[city], lw=1.6, label=city)
    for city, g in usgs.groupby("city"):
        ax.scatter(g.year, g.gpcd, color=cols[city], s=14, marker="o", facecolors="none", lw=0.9,
                   label=f"{city} (county only)" if city not in set(s.city) else None)
    ax.set_ylabel("gallons per person per day")
    ax.set_xlim(1980, 2025)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "demand.pdf")
    plt.close(fig)


def main() -> None:
    f = fit()
    cl = classes()
    gr = growth()
    usgs = D.usgs_county()
    data = {
        "_doc": "Demand model inputs (pipeline/demand_report.py). Gallons per person per day unless named.",
        "start": START, "years": list(range(START, END + 1)),
        "gpcd0": cl["gpcd0"], "business_gpcd": cl["business"], "res_gpcd": cl["res"],
        "mix": cl["mix"], "floor_gpcd": cl["floor"], "population0": cl["population0"],
        "growth": [gr["factor"][y] for y in range(START, END + 1)],
        "temp_per_f": f["temp"]["used"], "rain_per_in": f["rain"]["used"], "price_elasticity": f["price"]["used"],
        "climate": climate_changes(),
    }
    ENGINE_DATA.write_text(json.dumps(data) + "\n")

    rows = [{"term": k, "fit": f[k]["fit"], "se": f[k]["se"], "published": f[k]["published"],
             "passes": f[k]["passes"], "used": f[k]["used"]} for k in ("temp", "rain", "price")]
    pd.DataFrame(rows).to_csv(GENERATED / "demand_fit.csv", index=False)
    D.city_series().to_csv(GENERATED / "demand_cities.csv", index=False)
    figure(f, usgs)

    def mac(n, v):
        return f"\\newcommand{{\\Dem{n}}}{{{v}}}\n"

    sp = f["spans"]
    o = "% Written by pipeline/demand_report.py. Do not edit.\n"
    for city, key in (("Tucson", "Tucson"), ("Phoenix", "Phoenix"), ("El Paso", "ElPaso"), ("Albuquerque", "Albuquerque")):
        o += mac(f"{key}From", sp[city]["min"]) + mac(f"{key}To", sp[city]["max"])
    s = D.city_series().set_index(["city", "year"]).gpcd
    o += mac("TucsonFirst", f"{s['Tucson', sp['Tucson']['min']]:.0f}")
    o += mac("TucsonLast", f"{s['Tucson', 2024]:.0f}")
    o += mac("PhoenixFirst", f"{s['Phoenix', sp['Phoenix']['min']]:.0f}")
    o += mac("PhoenixLast", f"{s['Phoenix', 2024]:.0f}")
    o += mac("ElPasoLast", f"{s['El Paso', 2024]:.0f}")
    o += mac("AlbuquerqueLast", f"{s['Albuquerque', 2017]:.0f}")
    o += mac("NWeather", f["n_weather"]) + mac("NPrice", f["n_price"])
    o += mac("PriceFrom", f["price_years"][0]) + mac("PriceTo", f["price_years"][1])
    o += mac("TempFit", f"{100 * f['temp']['fit']:.1f}") + mac("TempSe", f"{100 * f['temp']['se']:.1f}")
    o += mac("RainFit", f"{100 * f['rain']['fit']:.1f}") + mac("RainSe", f"{100 * f['rain']['se']:.1f}")
    o += mac("PriceFit", f"{f['price']['fit']:.2f}") + mac("PriceSe", f"{f['price']['se']:.2f}")
    o += mac("TempUsed", f"{100 * f['temp']['used']:.1f}") + mac("PriceUsed", f"{f['price']['used']:.2f}")
    o += mac("RainUsed", f"{100 * f['rain']['used']:.1f}")
    for k in ("temp", "rain", "price"):
        o += mac(f"{k.capitalize()}Passes", "passes" if f[k]["passes"] else "fails")
    o += mac("Gpcd", f"{cl['gpcd0']:.0f}") + mac("ResGpcd", f"{cl['res0']:.0f}")
    o += mac("BusinessGpcd", f"{cl['business']:.0f}")
    o += mac("CoreShare", f"{100 * cl['mix']['core']:.0f}")
    o += mac("CoreRes", f"{cl['res']['core']:.0f}") + mac("SuburbRes", f"{cl['res']['suburb']:.0f}")
    o += mac("CoreRaw", f"{D.CLASS_GAL_PER_MONTH['core']:,.0f}") + mac("SuburbRaw", f"{D.CLASS_GAL_PER_MONTH['suburb']:,.0f}")
    o += mac("Floor", f"{cl['floor']:.0f}")
    o += mac("PimaBase", f"{gr['pima0']:,.0f}") + mac("PimaSixty", f"{gr['pima_2060']:,.0f}")
    o += mac("RateAfter", f"{100 * gr['rate_after_2060']:.2f}")
    o += mac("PimaHundred", f"{gr['factor'][END] * gr['pima0']:,.0f}")
    u = usgs.set_index(["city", "year"]).gpcd
    o += mac("UsgsElPasoTen", f"{u['El Paso', 2010]:.0f}")
    o += mac("UsgsTucsonFifteen", f"{u['Tucson', 2015]:.0f}")
    o += mac("UsgsPhoenixFifteen", f"{u['Phoenix', 2015]:.0f}")
    (GENERATED / "demand_numbers.tex").write_text(o)
    print(o)
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
