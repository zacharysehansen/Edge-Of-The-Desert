"""Fit and test the greenness model and write what the engine runs from (ticket 14).

Rules are in the methodology ("Greenness, fixed before fitting"). Writes
engine/greenness_data.json, publication/generated/greenness_numbers.tex,
greenness_test.csv, greenness_cities.csv and publication/figures/greenness.pdf.

    python -m pipeline.greenness_data     # Earth Engine pull, once
    python -m pipeline.greenness_report
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from engine import gbm
from pipeline import demand_data as D
from pipeline import greenness_data as G
from pipeline import urban_areas
from pipeline.paths import FIGURES, GENERATED, ROOT

ENGINE_DATA = ROOT / "engine" / "greenness_data.json"
FEATURES = ["gpcd", "impervious", "canopy", "temp_f", "rain_summer_in", "rain_winter_in"]
MONOTONE = [1, -1, 1, 0, 1, 1]
MIN_CLEAR = 3
BASE_YEARS = (2020, 2024)
CLIMATE_BASE = (2013, 2032)
START, END = 2026, 2100
M2_PER_ACRE = 4046.8564224


def model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="squared_error", max_iter=300, learning_rate=0.05,
                                         min_samples_leaf=10, monotonic_cst=MONOTONE,
                                         early_stopping=False, random_state=0)


def weather(station: str) -> pd.DataFrame:
    """May to October mean temperature (F) and rain, and the previous November to April rain (inches).

    Each season needs at least 90 percent of its days reported; rain is the
    mean daily rain over days reported times the season's days.
    """
    d = pd.read_csv(D.ghcn(station), parse_dates=["DATE"])
    d["t"] = (d.TMAX + d.TMIN) / 2
    m, y = d.DATE.dt.month, d.DATE.dt.year
    s = d[m.between(5, 10)].groupby(y[m.between(5, 10)])
    summer = pd.DataFrame({"temp_f": s.t.mean(), "n_t": s.t.count(),
                           "rain_summer_in": s.PRCP.mean() * 184, "n_p": s.PRCP.count()})
    summer = summer[(summer.n_t >= 166) & (summer.n_p >= 166)][["temp_f", "rain_summer_in"]]
    w = d[~m.between(5, 10)].copy()
    w["wy"] = np.where(w.DATE.dt.month >= 11, w.DATE.dt.year + 1, w.DATE.dt.year)
    g = w.groupby("wy")
    days = g.DATE.agg(lambda x: 182 if pd.Timestamp(year=int(x.dt.year.max()), month=1, day=1).is_leap_year else 181)
    winter = pd.DataFrame({"rain_winter_in": g.PRCP.mean() * days, "n_p": g.PRCP.count(), "days": days})
    winter = winter[winter.n_p >= 0.9 * winter.days][["rain_winter_in"]]
    return summer.join(winter, how="inner")


def table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """City-year rows with NDVI and inputs, and the rows dropped for too few clear observations."""
    g = pd.read_csv(G.CSV)
    g = g.drop_duplicates(["city", "year"]).sort_values(["city", "year"])
    dropped = g[(g.clear_median < MIN_CLEAR) | g.ndvi.isna()]
    g = g[(g.clear_median >= MIN_CLEAR) & g.ndvi.notna()]
    w = pd.concat([weather(c["station"]).assign(city=city) for city, c in D.CITIES.items()])
    w = w.reset_index(names="year")
    use = D.city_series()[["city", "year", "gpcd"]]
    t = g.merge(w, on=["city", "year"], how="left").merge(use, on=["city", "year"], how="left")
    return t.reset_index(drop=True), dropped


def loco(t: pd.DataFrame) -> pd.DataFrame:
    """Leave one city out: observed and predicted yearly change in NDVI."""
    rows = []
    for city in sorted(t.city.unique()):
        train, test = t[t.city != city], t[t.city == city].sort_values("year")
        train = train.dropna(subset=["temp_f", "rain_summer_in", "rain_winter_in"])
        m = model().fit(train[FEATURES], train.ndvi)
        pred = pd.Series(m.predict(test[FEATURES]), index=test.year.values)
        obs = pd.Series(test.ndvi.values, index=test.year.values)
        for y in obs.index:
            if y - 1 in obs.index:
                rows.append({"city": city, "year": y, "obs_change": obs[y] - obs[y - 1],
                             "pred_change": pred[y] - pred[y - 1], "obs": obs[y], "pred": pred[y]})
    return pd.DataFrame(rows)


def score(r: pd.DataFrame) -> pd.DataFrame:
    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))
    out = []
    for city, g in list(r.groupby("city")) + [("All", r)]:
        mo, nc = rmse(g.obs_change - g.pred_change), rmse(g.obs_change)
        out.append({"city": city, "n": len(g), "rmse_model": mo, "rmse_no_change": nc, "beats": mo < nc})
    return pd.DataFrame(out)


def climate_changes() -> dict:
    """Urban zone summer temperature change (F) and summer and winter rain ratios, against 2013 to 2032."""
    # climate_futures_runs.csv is already bias corrected (climate_futures_report writes the
    # corrected runs), so the base is used as it is. Until 2026-12-16 the correction was
    # applied to the base a second time (results, "A double correction of the climate runs").
    runs = pd.read_csv(GENERATED / "climate_futures_runs.csv")
    fut = pd.read_csv(GENERATED / "climate_futures.csv")
    base = runs[(runs.zone == "urban") & runs.model_year.between(*CLIMATE_BASE)].groupby("run")[
        ["summer_tmean", "summer_ppt", "winter_ppt"]].mean()
    out = {}
    for (f, dr, run), g in fut[fut.zone == "urban"].groupby(["future", "drought", "run"]):
        g = g.set_index("model_year").reindex(range(START, END + 1))
        out.setdefault(f"{f}|{dr}", {})[run] = {
            "dtemp_f": ((g.summer_tmean - base.loc[run, "summer_tmean"]) * 1.8).round(4).tolist(),
            "summer_rain_ratio": (g.summer_ppt / base.loc[run, "summer_ppt"]).round(4).tolist(),
            "winter_rain_ratio": (g.winter_ppt / base.loc[run, "winter_ppt"]).round(4).tolist()}
    return out


def figure(t: pd.DataFrame, r: pd.DataFrame) -> None:
    cols = {"Tucson": "#c2410c", "Phoenix": "#7c3aed", "El Paso": "#0f766e", "Albuquerque": "#1d4ed8",
            "Las Vegas": "#6b7280", "Las Cruces": "#a16207"}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for city, g in t.groupby("city"):
        ax.plot(g.year, g.ndvi, color=cols[city], lw=1.6, label=city)
        p = r[r.city == city]
        ax.plot(p.year, p.pred, color=cols[city], lw=0.9, ls="--")
    ax.set_ylabel("mean summer NDVI")
    ax.set_xlim(1985, 2025)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "greenness.pdf")
    plt.close(fig)


def main() -> None:
    t, dropped = table()
    r = loco(t)
    s = score(r)
    full = t.dropna(subset=["temp_f", "rain_summer_in", "rain_winter_in"])
    m = model().fit(full[FEATURES], full.ndvi)
    tuc = t[(t.city == "Tucson") & t.year.between(*BASE_YEARS)]
    ua = next(f for f in urban_areas.load()["features"] if f["properties"]["city"] == "Tucson")
    base = {k: float(tuc[k].mean()) for k in FEATURES}
    data = {
        "_doc": "Greenness model (pipeline/greenness_report.py). NDVI is mean May-October Landsat NDVI over Tucson's 2020 urban area.",
        "start": START, "base_inputs": base, "ndvi0": float(tuc.ndvi.mean()),
        "urban_area_acres": ua["properties"]["aland_m2"] / M2_PER_ACRE,
        "model": gbm.export(m, FEATURES), "climate": climate_changes(),
    }
    ENGINE_DATA.write_text(json.dumps(data) + "\n")
    s.to_csv(GENERATED / "greenness_test.csv", index=False)
    t.to_csv(GENERATED / "greenness_cities.csv", index=False)
    figure(t, r)

    def mac(n, v):
        return f"\\newcommand{{\\Grn{n}}}{{{v}}}\n"

    names = {"Tucson": "Tucson", "Phoenix": "Phoenix", "Las Vegas": "LasVegas", "Albuquerque": "Albuquerque",
             "El Paso": "ElPaso", "Las Cruces": "LasCruces", "All": "All"}
    o = "% Written by pipeline/greenness_report.py. Do not edit.\n"
    o += mac("Rows", len(t)) + mac("Dropped", len(dropped)) + mac("Changes", len(r))
    o += mac("CitiesBeaten", int(s[s.city != "All"].beats.sum()))
    o += mac("Passes", "passes" if (s[s.city != "All"].beats.sum() >= 4 and bool(s[s.city == "All"].beats.iloc[0])) else "fails")
    for _, x in s.iterrows():
        k = names[x.city]
        o += mac(f"{k}Model", f"{x.rmse_model:.4f}") + mac(f"{k}NoChange", f"{x.rmse_no_change:.4f}")
    o += mac("TucsonNdvi", f"{data['ndvi0']:.3f}")
    for c in ("Tucson", "Phoenix", "Las Vegas", "Albuquerque", "El Paso", "Las Cruces"):
        g = t[t.city == c]
        o += mac(f"{names[c]}First", f"{g.ndvi.iloc[0]:.3f}") + mac(f"{names[c]}Last", f"{g.ndvi.iloc[-1]:.3f}")
    o += mac("TucsonImpervious", f"{base['impervious']:.0f}") + mac("TucsonCanopy", f"{base['canopy']:.1f}")
    # how far each input moves the fitted model at Tucson's 2020 to 2024 inputs
    p0 = gbm.predict(data["model"], base)
    probes = {"WaterLow": ("gpcd", 0.8), "WaterHigh": ("gpcd", 1.2), "Paving": ("impervious", 1.3),
              "Canopy": ("canopy", 1.5), "SummerRainHalf": ("rain_summer_in", 0.5),
              "WinterRainHalf": ("rain_winter_in", 0.5)}
    for name, (k, mult) in probes.items():
        o += mac(f"Probe{name}", f"{gbm.predict(data['model'], base | {k: base[k] * mult}) - p0:+.4f}")
    o += mac("ProbeWarmer", f"{gbm.predict(data['model'], base | {'temp_f': base['temp_f'] + 3}) - p0:+.4f}")
    # size of the second bias correction removed on 2026-12-16, over the runs the futures use
    corr = pd.read_csv(GENERATED / "climate_futures_correction.csv")
    used = corr[(corr.zone == "urban") & corr.run.isin(pd.read_csv(GENERATED / "climate_futures.csv").run.unique())]
    o += mac("CorrWinterMin", f"{used.winter_ppt_ratio.min():.2f}") + mac("CorrWinterMax", f"{used.winter_ppt_ratio.max():.2f}")
    o += mac("CorrSummerMin", f"{used.summer_ppt_ratio.min():.2f}") + mac("CorrSummerMax", f"{used.summer_ppt_ratio.max():.2f}")
    o += mac("CorrTempMin", f"{1.8 * used.summer_tmean_shift.min():.1f}") + mac("CorrTempMax", f"{1.8 * used.summer_tmean_shift.max():.1f}")
    late = {f: [] for f in ("dry", "middle", "wet")}
    for key, runs_ in data["climate"].items():
        f, dr = key.split("|")
        if dr == "off":
            late[f] += [(np.mean(v["winter_rain_ratio"][-30:]), np.mean(v["summer_rain_ratio"][-30:]),
                         np.mean(v["dtemp_f"][-30:])) for v in runs_.values()]
    for f, v in late.items():
        w, sm, dt = np.mean(v, axis=0)
        k = f.capitalize()
        o += mac(f"Late{k}Winter", f"{w:.2f}") + mac(f"Late{k}Summer", f"{sm:.2f}") + mac(f"Late{k}Warming", f"{dt:.1f}")
    (GENERATED / "greenness_numbers.tex").write_text(o)
    print(s.to_string())
    print("dropped", dropped[["city", "year", "clear_median"]].to_string())


if __name__ == "__main__":
    main()
