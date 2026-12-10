"""Fit and test the bird model, build the bird index and what the engine runs from (ticket 17).

Rules are in the methodology ("Birds, fixed before fitting"). Writes
engine/birds_data.json, publication/generated/birds_numbers.tex,
birds_test.csv, birds_index.csv, birds_species.csv and
publication/figures/birds.pdf. Checklist level data stays in data/raw (eBird's
terms of use); only city and year summaries are written to the repository.

    python -I pipeline/birds_data.py      # once: taxonomy, NHD water, NDVI at checklists
    python -I pipeline/birds_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import gbm  # noqa: E402
from pipeline import birds_data as B  # noqa: E402
from pipeline import demand_data as D  # noqa: E402
from pipeline import greenness_report as GR  # noqa: E402
from pipeline import river_data as R  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

ENGINE_DATA = ROOT / "engine" / "birds_data.json"
FEATURES = ["duration_min", "distance_km", "observers", "traveling", "hour", "doy", "ndvi500", "water", "temp_f"]
MONOTONE = {"all": [1, 1, 1, 0, 0, 0, 0, 0, 0], "riparian": [1, 1, 1, 0, 0, 0, 1, 1, 0]}
GROUPS = ("all", "riparian")
STANDARD = {"duration_min": 60.0, "distance_km": 1.0, "observers": 1.0, "traveling": 1, "hour": 7.0, "doy": 151}
EFFORT = ("duration_min", "distance_km", "observers")
BASE_YEARS = (2020, 2024)
MIN_SHARE = 0.01
MIN_CHECKLISTS = 50
RIPARIAN_FAMILIES = ("Anatidae", "Podicipedidae", "Ardeidae", "Threskiornithidae", "Rallidae",
                     "Charadriidae", "Recurvirostridae", "Scolopacidae", "Alcedinidae")
RIPARIAN_SONGBIRDS = ("Geothlypis trichas", "Melospiza melodia", "Setophaga petechia", "Cardellina pusilla")
COUNTY = {"Tucson": "US-AZ-019", "Phoenix": "US-AZ-013", "Las Vegas": "US-NV-003",
          "Albuquerque": "US-NM-001", "El Paso": "US-TX-141", "Las Cruces": "US-NM-013"}
GRID_DNDVI = np.round(np.arange(-0.05, 0.0501, 0.005), 4)
GRID_DTEMP = np.arange(-2.0, 12.01, 1.0)
BIN_MILES = 0.5


def model(group: str) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="poisson", max_iter=500, learning_rate=0.05,
                                         monotonic_cst=MONOTONE[group], early_stopping=True,
                                         validation_fraction=0.1, random_state=0)


# --- data -------------------------------------------------------------------

def flowing_miles(year: int) -> dict:
    """Santa Cruz miles flowing in June by reach: Living River 2013 to 2024; the full
    northwest reach before 2013 (it flowed to the end of the study reach in 2013, before
    the plant upgrades) and no Heritage flow before 2020."""
    nw = R.NW_JUNE_MILES.get(year, 23.0 if year < 2013 else R.NW_JUNE_MILES[2024])
    her = R.HERITAGE_JUNE_MILES.get(year, 0.0 if year < 2020 else R.HERITAGE_JUNE_MILES[2024])
    return {"heritage": her, "northwest": nw}


def river_flag(sc: pd.DataFrame, miles: dict) -> np.ndarray:
    f = np.zeros(len(sc), bool)
    for k in ("heritage", "northwest"):
        f |= ((sc[f"{k}_dist_m"] <= B.NEAR_M) & (sc[f"{k}_mile"] >= 0) & (sc[f"{k}_mile"] <= miles[k])).values
    return f


def species_sets(ck: pd.DataFrame, ct: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tax = B.taxonomy().set_index("sciName")
    ex = B.exotic()
    ct = ct.merge(ck[["checklist", "city", "year"]], on="checklist")
    ct["county"] = ct.city.map(COUNTY)
    ct = ct.merge(ex, on=["county", "species"], how="left")
    ct = ct[ct.introduced_share.fillna(0) < 0.5]
    recent = ck[ck.year.between(*BASE_YEARS)]
    n = recent.groupby("city").size()
    share = ct[ct.year.between(*BASE_YEARS)].groupby(["species", "city"]).size().unstack(fill_value=0) / n
    keep = share[(share >= MIN_SHARE).any(axis=1)].index
    fam = tax.reindex(keep).familySciName
    riparian = [s for s in keep if fam.get(s) in RIPARIAN_FAMILIES or s in RIPARIAN_SONGBIRDS]
    sp = pd.DataFrame({"species": keep, "common": tax.reindex(keep).comName.values, "family": fam.values,
                       "riparian": [s in riparian for s in keep]})
    return ct[ct.species.isin(keep)], {"all": list(keep), "riparian": riparian, "table": sp}


def table() -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    ck = B.checklists()
    loc = B.locations(ck)
    loc["water_dist_m"] = B.water_distance(loc)
    sc = B.santa_cruz_miles(loc)
    loc = pd.concat([loc, sc], axis=1)
    nd = pd.read_csv(B.OUT / "location_ndvi.csv").drop_duplicates(["city", "locality", "year"])
    ck = ck.merge(loc.drop(columns=["lat", "lon"]), on=["city", "locality"])
    ck = ck.merge(nd, on=["city", "locality", "year"], how="left")
    w = pd.concat([GR.weather(c["station"]).assign(city=city) for city, c in D.CITIES.items()]).reset_index(names="year")
    ck = ck.merge(w[["city", "year", "temp_f"]], on=["city", "year"], how="left")
    ck["water"] = (ck.water_dist_m <= B.NEAR_M).values
    for y, g in ck.groupby("year"):
        ck.loc[g.index, "water"] = g.water.values | river_flag(g, flowing_miles(int(y)))
    ck["water"] = ck.water.astype(int)
    ct, sets = species_sets(ck, B.counts(set(ck.checklist)))
    for g in GROUPS:
        n = ct[ct.species.isin(sets[g])].groupby("checklist").size()
        ck[f"n_{g}"] = ck.checklist.map(n).fillna(0).astype(int)
    return ck, loc, sets, nd


# --- test -------------------------------------------------------------------

def loco(ck: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    for city in sorted(ck.city.unique()):
        train, test = ck[ck.city != city], ck[ck.city == city]
        m = model(group).fit(train[FEATURES], train[f"n_{group}"])
        t = test.assign(pred=m.predict(test[FEATURES]))
        g = t.groupby("year").agg(n=("pred", "size"), obs=(f"n_{group}", "mean"), pred=("pred", "mean"))
        g = g[g.n >= MIN_CHECKLISTS]
        for y in g.index:
            if y - 1 in g.index:
                rows.append({"group": group, "city": city, "year": y, "obs_change": g.obs[y] - g.obs[y - 1],
                             "pred_change": g.pred[y] - g.pred[y - 1]})
    return pd.DataFrame(rows)


def score(r: pd.DataFrame) -> pd.DataFrame:
    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))
    out = []
    for (grp, city), g in list(r.groupby(["group", "city"])) + [((k, "All"), v) for k, v in r.groupby("group")]:
        mo, nc = rmse(g.obs_change - g.pred_change), rmse(g.obs_change)
        out.append({"group": grp, "city": city, "n": len(g), "rmse_model": mo, "rmse_no_change": nc, "beats": mo < nc})
    return pd.DataFrame(out)


# --- index ------------------------------------------------------------------

def base_locations(ck: pd.DataFrame, city: str) -> pd.DataFrame:
    b = ck[(ck.city == city) & ck.year.between(*BASE_YEARS)]
    return b.drop_duplicates("locality")[["locality", "water_dist_m", "heritage_dist_m", "heritage_mile",
                                          "northwest_dist_m", "northwest_mile"]].reset_index(drop=True)


def standard_rows(L: pd.DataFrame, ndvi500, water, temp_f) -> pd.DataFrame:
    x = pd.DataFrame({k: np.full(len(L), v, dtype=float) for k, v in STANDARD.items()})
    x["ndvi500"], x["water"], x["temp_f"] = ndvi500, np.asarray(water, float), temp_f
    return x[FEATURES]


def index_series(ck, nd, models, city) -> pd.DataFrame:
    L = base_locations(ck, city)
    temps = ck[ck.city == city].groupby("year").temp_f.first()
    rows = []
    for y in range(2002, 2025):
        n = nd[(nd.city == city) & (nd.year == y)].set_index("locality").ndvi500.reindex(L.locality).values
        water = (L.water_dist_m <= B.NEAR_M).values | river_flag(L, flowing_miles(y))
        x = standard_rows(L, n, water, temps.get(y, np.nan))
        rows.append({"city": city, "year": y, **{g: float(models[g].predict(x).mean()) for g in GROUPS}})
    s = pd.DataFrame(rows)
    for g in GROUPS:
        s[f"{g}_index"] = 100 * s[g] / s[s.year.between(*BASE_YEARS)][g].mean()
    return s


def effort_effects(ck, models) -> dict:
    """Change in the standard prediction from the 10th to the 90th percentile of each effort input."""
    out = {}
    tuc = ck[(ck.city == "Tucson") & ck.year.between(*BASE_YEARS)]
    for g in GROUPS:
        for k in EFFORT:
            lo, hi = np.percentile(ck[k], [10, 90])
            xs = [tuc[FEATURES].assign(**{kk: v for kk, v in STANDARD.items() if kk != k}).assign(**{k: v})
                  for v in (lo, hi)]
            p = [models[g].predict(x).mean() for x in xs]
            out[(g, k)] = {"lo": float(lo), "hi": float(hi), "pred_lo": float(p[0]), "pred_hi": float(p[1])}
    return out


def engine_tables(ck, nd, models) -> dict:
    """Tucson: sums of standard predictions over 2020 to 2024 locations on a grid of
    NDVI shift and temperature change. Locations within 500 m of a Santa Cruz reach and
    not of other water are binned by river mile, with water on and off."""
    L = base_locations(ck, "Tucson")
    n0 = (nd[(nd.city == "Tucson") & nd.year.between(*BASE_YEARS)].groupby("locality").ndvi500.mean()
          .reindex(L.locality).values)
    temps = ck[ck.city == "Tucson"].groupby("year").temp_f.first()
    t0 = float(temps.loc[BASE_YEARS[0]:BASE_YEARS[1]].mean())
    static = (L.water_dist_m <= B.NEAR_M).values
    bins, key = [], np.full(len(L), -1)
    for k in ("heritage", "northwest"):
        near = (L[f"{k}_dist_m"] <= B.NEAR_M).values & (L[f"{k}_mile"] >= 0).values & ~static & (key < 0)
        length = R.REACH_MILES[k]
        near &= (L[f"{k}_mile"] <= length).values
        for b in sorted(set(np.floor(L.loc[near, f"{k}_mile"] / BIN_MILES).astype(int))):
            idx = near & (np.floor(L[f"{k}_mile"] / BIN_MILES).astype(int) == b).values
            key[idx] = len(bins)
            bins.append({"reach": k, "mile": float((b + 0.5) * BIN_MILES), "n": int(idx.sum())})
    out = {"n_locations": int(len(L)), "temp0_f": t0, "dndvi": GRID_DNDVI.tolist(), "dtemp": GRID_DTEMP.tolist(),
           "bins": bins, "groups": {}}
    for g in GROUPS:
        other = np.zeros((len(GRID_DNDVI), len(GRID_DTEMP)))
        binned = np.zeros((len(bins), 2, len(GRID_DNDVI), len(GRID_DTEMP)))
        for i, dn in enumerate(GRID_DNDVI):
            for j, dt in enumerate(GRID_DTEMP):
                for w in (0, 1):
                    water = static | (w == 1)
                    p = models[g].predict(standard_rows(L, n0 + dn, water, t0 + dt))
                    if w == 0:
                        other[i, j] = p[(key < 0)].sum()
                    for b in range(len(bins)):
                        binned[b, w, i, j] = p[key == b].sum()
        out["groups"][g] = {"other": other.round(6).tolist(), "bins": binned.round(6).tolist()}
    return out


def tbc_changes() -> pd.DataFrame | None:
    """Tucson Bird Count spring counts: mean change in species per point between consecutive
    years over the points counted in both, as a percent of the earlier year's mean."""
    try:
        t = B.tbc()
    except Exception as e:  # the portal is a volunteer server; the check is reported only if it answers
        print("TBC unavailable", e)
        return None
    rows = []
    for y in sorted(t.year.unique()):
        a, b = t[t.year == y - 1].set_index("site").species, t[t.year == y].set_index("site").species
        both = a.index.intersection(b.index)
        if len(both) >= 20:
            rows.append({"year": int(y), "points": len(both),
                         "tbc_change": 100 * (b[both].mean() - a[both].mean()) / a[both].mean()})
    return pd.DataFrame(rows)


def figure(idx: pd.DataFrame) -> None:
    cols = {"Tucson": "#c2410c", "Phoenix": "#7c3aed", "El Paso": "#0f766e", "Albuquerque": "#1d4ed8",
            "Las Vegas": "#6b7280", "Las Cruces": "#a16207"}
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.0), sharey=True)
    for ax, g, title in zip(axes, GROUPS, ("Native birds", "Riparian birds")):
        for city, s in idx.groupby("city"):
            ax.plot(s.year, s[f"{g}_index"], color=cols[city], lw=1.4, label=city)
        ax.axhline(100, color="#9ca3af", lw=0.6)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("index (2020 to 2024 = 100)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=6, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "birds.pdf")
    plt.close(fig)


def main() -> None:
    ck, loc, sets, nd = table()
    print(len(ck), "checklists;", len(sets["all"]), "species,", len(sets["riparian"]), "riparian", flush=True)
    r = pd.concat([loco(ck, g) for g in GROUPS])
    s = score(r)
    print(s.to_string(), flush=True)
    models = {g: model(g).fit(ck[FEATURES], ck[f"n_{g}"]) for g in GROUPS}
    idx = pd.concat([index_series(ck, nd, models, c) for c in sorted(ck.city.unique())])
    eff = effort_effects(ck, models)
    tables = engine_tables(ck, nd, models)

    # direction check: Tucson riparian prediction with the Santa Cruz reaches dry, as in 2020 to 2024, and full
    def tucson(group, miles):
        L = base_locations(ck, "Tucson")
        n0 = (nd[(nd.city == "Tucson") & nd.year.between(*BASE_YEARS)].groupby("locality").ndvi500.mean()
              .reindex(L.locality).values)
        water = (L.water_dist_m <= B.NEAR_M).values | river_flag(L, miles)
        return float(models[group].predict(standard_rows(L, n0, water, tables["temp0_f"])).mean())
    today = {k: float(np.mean([flowing_miles(y)[k] for y in range(BASE_YEARS[0], BASE_YEARS[1] + 1)]))
             for k in ("heritage", "northwest")}
    dirs = {g: {"dry": tucson(g, {"heritage": 0.0, "northwest": 0.0}), "today": tucson(g, today),
                "full": tucson(g, dict(R.REACH_MILES))} for g in GROUPS}

    data = {"_doc": "Bird index tables for Tucson (pipeline/birds_report.py). Sums of the standard checklist "
                    "prediction over 2020-2024 checklist locations; divide by n_locations.",
            "today_miles": today, **tables}
    ENGINE_DATA.write_text(json.dumps(data) + "\n")
    s.to_csv(GENERATED / "birds_test.csv", index=False)
    idx.to_csv(GENERATED / "birds_index.csv", index=False, float_format="%.3f")
    sets["table"].to_csv(GENERATED / "birds_species.csv", index=False)
    figure(idx)

    def mac(n, v):
        return f"\\newcommand{{\\Bird{n}}}{{{v}}}\n"

    names = {"Tucson": "Tucson", "Phoenix": "Phoenix", "Las Vegas": "LasVegas", "Albuquerque": "Albuquerque",
             "El Paso": "ElPaso", "Las Cruces": "LasCruces", "All": "All"}
    o = "% Written by pipeline/birds_report.py. Do not edit.\n"
    o += mac("Checklists", f"{len(ck):,}") + mac("Locations", f"{ck.locality.nunique():,}")
    o += mac("Species", len(sets["all"])) + mac("Riparian", len(sets["riparian"]))
    for c, k in names.items():
        if c != "All":
            o += mac(f"N{k}", f"{(ck.city == c).sum():,}")
    passes = True
    for g, G in (("all", "All"), ("riparian", "Rip")):
        sg = s[s.group == g]
        beaten = int(sg[sg.city != "All"].beats.sum())
        pooled = bool(sg[sg.city == "All"].beats.iloc[0])
        passes &= beaten >= 4 and pooled
        o += mac(f"{G}Beaten", beaten)
        for _, x in sg.iterrows():
            o += mac(f"{G}{names[x.city]}Model", f"{x.rmse_model:.2f}") + mac(f"{G}{names[x.city]}NoChange", f"{x.rmse_no_change:.2f}")
        d = dirs[g]
        o += mac(f"{G}Dry", f"{100 * d['dry'] / d['today']:.1f}") + mac(f"{G}Full", f"{100 * d['full'] / d['today']:.1f}")
        for k, short in (("duration_min", "Duration"), ("distance_km", "Distance"), ("observers", "Observers")):
            e = eff[(g, k)]
            o += mac(f"{G}{short}Pct", f"{100 * (e['pred_hi'] / e['pred_lo'] - 1):.0f}")
            o += mac(f"{G}{short}Lo", f"{e['lo']:g}") + mac(f"{G}{short}Hi", f"{e['hi']:g}")
        o += mac(f"{G}Standard", f"{dirs[g]['today']:.1f}")
    rip_dir = dirs["riparian"]["dry"] < dirs["riparian"]["today"] < dirs["riparian"]["full"] + 1e-9
    o += mac("DirectionHolds", "holds" if rip_dir else "fails")
    o += mac("Passes", "passes" if (passes and rip_dir) else "fails")
    tuc = idx[idx.city == "Tucson"].set_index("year")
    o += mac("TucsonAllFirst", f"{tuc.all_index.iloc[0]:.0f}") + mac("TucsonRipFirst", f"{tuc.riparian_index.iloc[0]:.0f}")
    # the fitted temperature response at Tucson, which the engine does not use (amendment 2026-12-09)
    from engine import birds as EB
    EB.load.cache_clear()
    EB._base.cache_clear()
    for dt, word in ((1, "One"), (2, "Two"), (3, "Three"), (4, "Four"), (8, "Eight")):
        o += mac(f"Temp{word}All", f"{EB.index('all', 0.0, dt, today):.0f}")
        o += mac(f"Temp{word}Rip", f"{EB.index('riparian', 0.0, dt, today):.0f}")
    for dn, k in ((-0.02, "Minus"), (0.02, "Plus")):
        o += mac(f"Ndvi{k}All", f"{EB.index('all', dn, 0.0, today):.1f}")
        o += mac(f"Ndvi{k}Rip", f"{EB.index('riparian', dn, 0.0, today):.1f}")
    tw = GR.weather(D.CITIES["Tucson"]["station"]).temp_f.loc[2002:2024]
    o += mac("TucsonTempMin", f"{tw.min():.1f}") + mac("TucsonTempMax", f"{tw.max():.1f}")
    # Tucson Bird Count check: yearly change in species per point at points counted both years
    tbc = tbc_changes()
    if tbc is not None:
        m = tbc.merge(tuc.all_index.diff().rename("model_change").reset_index(), on="year").dropna()
        o += mac("TbcYears", len(m)) + mac("TbcFrom", int(m.year.min()) - 1) + mac("TbcTo", int(m.year.max()))
        o += mac("TbcCorr", f"{np.corrcoef(m.tbc_change, m.model_change)[0, 1]:.2f}")
        o += mac("TbcSign", int((np.sign(m.tbc_change) == np.sign(m.model_change)).sum()))
        o += mac("TbcPoints", f"{int(tbc.points.median()):,}")
        m.to_csv(GENERATED / "birds_tbc.csv", index=False, float_format="%.3f")
    (GENERATED / "birds_numbers.tex").write_text(o)
    print(o)
    print(dirs)


if __name__ == "__main__":
    main()
