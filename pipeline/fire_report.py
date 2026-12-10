"""Fit and test the wildfire model and write what the engine runs from (ticket 15).

Rules are in the methodology ("Wildfire, fixed before fitting"). Writes
engine/fire_data.json, publication/generated/fire_numbers.tex, fire_test.csv,
fire_cities.csv and publication/figures/wildfire.pdf.

    python -I pipeline/fire_data.py     # counts, housing and Earth Engine pull, once
    python -m pipeline.fire_report
"""

from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from engine import gbm
from pipeline import demand_data as D
from pipeline import fire_data as F
from pipeline.paths import FIGURES, GENERATED, ROOT

# the trees failed their test; the engine runs from the revision (pipeline/fire_revision_report.py)
ENGINE_DATA = ROOT / "engine" / "fire_trees_data.json"
FEATURES = ["housing", "vpd_kpa", "rain_winter_in"]
MONOTONE = [1, 1, 1]
BASE_YEARS = (2020, 2024)
PER_KM2 = 1000.0
# Wilder et al. (2021): 4.43 km2 mapped in 2018, a mean of 49.2 km2 after 30 years without control
BUFFEL_2018, BUFFEL_30, BUFFEL_START, BUFFEL_YEARS = 4.43, 49.2, 2018, 30
CITY_ORDER = ("Tucson", "Phoenix", "Las Vegas", "Albuquerque", "El Paso", "Las Cruces")
NAMES = {"Tucson": "Tucson", "Phoenix": "Phoenix", "Las Vegas": "LasVegas", "Albuquerque": "Albuquerque",
         "El Paso": "ElPaso", "Las Cruces": "LasCruces", "All": "All"}


def model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05,
                                         min_samples_leaf=10, monotonic_cst=MONOTONE,
                                         early_stopping=False, random_state=0)


def buffel_rate() -> float:
    return (BUFFEL_30 / BUFFEL_2018) ** (1 / BUFFEL_YEARS) - 1


def buffel_km2(year: int) -> float:
    """Buffelgrass area: Wilder's growth from 2018, back cast before 2018, held after 2048."""
    y = min(year, BUFFEL_START + BUFFEL_YEARS)
    return BUFFEL_2018 * (1 + buffel_rate()) ** (y - BUFFEL_START)


def winter_rain(station: str) -> pd.Series:
    """November to April rain (inches) by the year it ends; at least 90 percent of days reported."""
    d = pd.read_csv(D.ghcn(station), parse_dates=["DATE"])
    w = d[~d.DATE.dt.month.between(5, 10)].copy()
    w["wy"] = np.where(w.DATE.dt.month >= 11, w.DATE.dt.year + 1, w.DATE.dt.year)
    g = w.groupby("wy")
    days = pd.Series({y: 182 if pd.Timestamp(year=int(y), month=1, day=1).is_leap_year else 181 for y in g.groups})
    out = g.PRCP.mean() * days
    return out[g.PRCP.count() >= 0.9 * days].rename("rain_winter_in")


def housing_by_year(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in h.iterrows():
        hu = np.interp(list(F.YEARS), F.DECADES, [r[f"hu{d}"] for d in F.DECADES])
        rows += [{"city": r.city, "year": y, "housing_units": v, "housing": v / r.km2} for y, v in zip(F.YEARS, hu)]
    return pd.DataFrame(rows)


def table() -> pd.DataFrame:
    f = pd.read_csv(F.FIRES_CSV)
    h = pd.read_csv(F.HOUSING_CSV)
    km2 = h.set_index("city").km2
    counts = f.groupby(["city", "year"]).size().rename("fires")
    nonfed = f[f.source == "NONFED"].groupby(["city", "year"]).size().rename("nonfed")
    idx = pd.MultiIndex.from_product([CITY_ORDER, list(F.YEARS)], names=["city", "year"])
    t = pd.DataFrame(index=idx).join(counts).join(nonfed).fillna(0).reset_index()
    t["km2"] = t.city.map(km2)
    t["rate"] = t.fires / t.km2 * PER_KM2
    t = t.merge(housing_by_year(h), on=["city", "year"])
    g = pd.read_csv(F.GRIDMET_CSV)
    t = t.merge(g[["city", "year", "vpd_kpa", "temp_c"]], on=["city", "year"])
    w = pd.concat([winter_rain(D.CITIES[c]["station"]).to_frame().assign(city=c) for c in CITY_ORDER])
    t = t.merge(w.reset_index(names="year"), on=["city", "year"], how="left")
    return t


def fit(rows: pd.DataFrame) -> HistGradientBoostingRegressor:
    rows = rows.dropna(subset=FEATURES)
    return model().fit(rows[FEATURES], rows.rate, sample_weight=rows.km2)


def loco(t: pd.DataFrame) -> pd.DataFrame:
    """Leave one city out: observed and predicted yearly change in fire rate."""
    rows = []
    for city in CITY_ORDER:
        m = fit(t[t.city != city])
        test = t[(t.city == city)].dropna(subset=FEATURES).sort_values("year")
        pred = pd.Series(m.predict(test[FEATURES]), index=test.year.values)
        obs = pd.Series(test.rate.values, index=test.year.values)
        for y in obs.index:
            if y - 1 in obs.index:
                rows.append({"city": city, "year": y, "obs_change": obs[y] - obs[y - 1],
                             "pred_change": pred[y] - pred[y - 1], "obs": obs[y], "pred": pred[y]})
    return pd.DataFrame(rows)


def score(r: pd.DataFrame) -> pd.DataFrame:
    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))
    out = []
    for city, g in [(c, r[r.city == c]) for c in CITY_ORDER] + [("All", r)]:
        mo, nc = rmse(g.obs_change - g.pred_change), rmse(g.obs_change)
        out.append({"city": city, "n": len(g), "rmse_model": mo, "rmse_no_change": nc, "beats": mo < nc,
                    "corr": float(np.corrcoef(g.obs_change, g.pred_change)[0, 1]) if g.pred_change.std() > 0 else float("nan")})
    return pd.DataFrame(out)


def es_kpa(t_c: float) -> float:
    """Saturation vapor pressure (kPa), Tetens."""
    return 0.6108 * math.exp(17.27 * t_c / (t_c + 237.3))


def figure(t: pd.DataFrame, r: pd.DataFrame, hist: pd.DataFrame, cuts: list[float], name: str = "wildfire") -> None:
    cols = {"Tucson": "#c2410c", "Phoenix": "#7c3aed", "El Paso": "#0f766e", "Albuquerque": "#1d4ed8",
            "Las Vegas": "#6b7280", "Las Cruces": "#a16207"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
    for city in [c for c in CITY_ORDER if c in set(t.city)]:
        g = t[t.city == city]
        a1.plot(g.year, g.rate, color=cols[city], lw=1.4, label=city)
        p = r[r.city == city]
        a1.plot(p.year, p.pred, color=cols[city], lw=0.9, ls="--")
    a1.set_ylabel("fires of 10 acres or more\nper 1,000 km$^2$ per year")
    a2.bar(hist.year, hist.fires, color="#d1d5db", width=0.8, label="counted")
    a2.plot(hist.year, hist.expected, color="#c2410c", lw=1.6, label="expected")
    for c in cuts:
        a2.axhline(c, color="#6b7280", lw=0.7, ls=":")
    a2.set_ylabel("Tucson fires per year")
    for ax in (a1, a2):
        ax.set_xlim(1991, 2025)
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    a2.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def main() -> None:
    t = table()
    r = loco(t)
    s = score(r)
    m = fit(t)
    exported = gbm.export(m, FEATURES)
    tuc = t[t.city == "Tucson"].set_index("year")
    b = tuc.loc[BASE_YEARS[0]:BASE_YEARS[1]]
    base = {k: float(b[k].mean()) for k in FEATURES}
    p0 = gbm.predict(exported, base)
    grass = float(pd.read_csv(F.GRASS_CSV).grass_km2.mean())
    buffel0 = float(np.mean([buffel_km2(y) for y in range(BASE_YEARS[0], BASE_YEARS[1] + 1)]))
    fires0 = float(b.fires.mean())

    def term(year):
        return (grass + buffel_km2(year)) / (grass + buffel0)

    hist = tuc.dropna(subset=FEATURES).copy()
    hist["expected"] = [fires0 * gbm.predict(exported, {k: row[k] for k in FEATURES}) / p0 * term(y)
                        for y, row in hist.iterrows()]
    hist = hist.reset_index()
    cuts = [float(x) for x in np.quantile(hist.expected, [1 / 3, 2 / 3])]
    dem = json.loads((ROOT / "engine" / "demand_data.json").read_text())
    data = {
        "_doc": "Wildfire model (pipeline/fire_report.py). Expected fires of at least 10 acres a year in Tucson's fire "
                "area (2020 urban area plus a 10 km band); rate per 1,000 km2; housing is WUI housing units per km2.",
        "base_inputs": base, "base_temp_c": float(b.temp_c.mean()), "fires0": fires0, "km2": float(tuc.km2.iloc[0]),
        "suburb0": dem["population0"] * dem["mix"]["suburb"],
        "grass_km2": grass, "buffel": {"km2_2018": BUFFEL_2018, "rate": buffel_rate(), "start": BUFFEL_START,
                                       "hold_after": BUFFEL_START + BUFFEL_YEARS, "base_km2": buffel0},
        "cuts": cuts, "model": exported,
    }
    ENGINE_DATA.write_text(json.dumps(data) + "\n")
    s.to_csv(GENERATED / "fire_test.csv", index=False)
    t.to_csv(GENERATED / "fire_cities.csv", index=False)
    figure(t, r, hist, cuts)

    def mac(n, v):
        return f"\\newcommand{{\\Fire{n}}}{{{v}}}\n"

    o = "% Written by pipeline/fire_report.py. Do not edit.\n"
    beaten = int(s[s.city != "All"].beats.sum())
    passes = beaten >= 4 and bool(s[s.city == "All"].beats.iloc[0])
    o += mac("Rows", len(t.dropna(subset=FEATURES))) + mac("Changes", len(r)) + mac("CitiesBeaten", beaten)
    o += mac("Passes", "passes" if passes else "fails") + mac("Counted", int(t.fires.sum()))
    o += mac("NonfedPct", f"{100 * t.nonfed.sum() / t.fires.sum():.0f}")
    for _, x in s.iterrows():
        k = NAMES[x.city]
        o += mac(f"{k}Model", f"{x.rmse_model:.2f}") + mac(f"{k}NoChange", f"{x.rmse_no_change:.2f}")
    for c in CITY_ORDER:
        g = t[t.city == c]
        k = NAMES[c]
        o += mac(f"{k}Fires", int(g.fires.sum())) + mac(f"{k}Km", f"{g.km2.iloc[0]:,.0f}")
        o += mac(f"{k}Rate", f"{g.rate.mean():.1f}")
        o += mac(f"{k}NonfedPct", f"{100 * g.nonfed.sum() / max(g.fires.sum(), 1):.0f}")
        h = g.set_index("year")
        o += mac(f"{k}HousingNinetyTwo", f"{h.housing.loc[1992]:.0f}") + mac(f"{k}HousingTwenty", f"{h.housing.loc[2020]:.0f}")
    o += mac("TucsonFiresZero", f"{fires0:.1f}") + mac("TucsonVpd", f"{base['vpd_kpa']:.2f}")
    o += mac("TucsonTempC", f"{data['base_temp_c']:.1f}") + mac("GrassKm", f"{grass:.0f}")
    o += mac("BuffelRate", f"{100 * buffel_rate():.1f}") + mac("BuffelBase", f"{buffel0:.1f}")
    o += mac("BuffelTermMax", f"{term(2048):.3f}")
    o += mac("CutLow", f"{cuts[0]:.1f}") + mac("CutHigh", f"{cuts[1]:.1f}")
    o += mac("ExpMin", f"{hist.expected.min():.1f}") + mac("ExpMax", f"{hist.expected.max():.1f}")
    # how far each input moves the fitted model at Tucson's 2020 to 2024 inputs, as a ratio
    probes = {"HousingUp": ("housing", 1.2), "VpdUp": ("vpd_kpa", 1.1), "WinterHalf": ("rain_winter_in", 0.5),
              "WinterDouble": ("rain_winter_in", 2.0)}
    for name, (k, mult) in probes.items():
        o += mac(f"Probe{name}", f"{100 * (gbm.predict(exported, base | {k: base[k] * mult}) / p0 - 1):+.0f}")
    (GENERATED / "fire_numbers.tex").write_text(o)
    print(s.to_string())
    print(t.groupby("city")[["fires", "nonfed", "rate", "housing", "vpd_kpa", "rain_winter_in"]].mean())
    print(hist[["year", "fires", "expected"]].to_string(), cuts)


if __name__ == "__main__":
    main()
