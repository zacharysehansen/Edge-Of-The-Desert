"""Inputs to the three zone budget, 1940 to 2010 (ticket 06).

Every term is acre feet per zone per model year. Sources, decided before any
fitting (publication results, December 6, 2026):

- Pumping, mountain front recharge, underflow from Altar and Falcon Valleys
  and incidental recharge: the ADWR model's stress periods (ticket 02).
- Recharge at constructed facilities (basins and injection wells): ADWR's
  yearly accounting from 1993, the first Tucson AMA year in the Recharge
  Dashboard, in calibration and test years alike. The model's own recharge in
  those cells is reset to its 1940 to 1984 mean from 1993 on, and ADWR's total
  is split among the zones in proportion to the model's facility recharge
  above that baseline in the same year. Before 1993 the model's value stays.
- Channel recharge from storm flow: a submodel of winter and summer PRISM
  precipitation, fitted to the model's channel recharge, used in every year.
- Effluent reach (Santa Cruz below the Roger Road plant, including the
  managed in channel facilities): a submodel of annual flow at the USGS gages
  at Cortaro and Trico Road, fitted to the model's effluent reach recharge
  (after facility cells are reset) in the years both exist, used in every
  year with gage data. Years without gage data before 2011 keep the model's
  value. ADWR's "managed" effluent storage is inside this term and is not
  added again.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import adwr_model as am, recharge as r, zones

CONSTRUCTED_KINDS = ("cap_constructed", "effluent_constructed", "surface_water_constructed")
ADWR_FIRST_YEAR = 1993
GAGES = {"09486500": "cortaro", "09486520": "trico"}
CFS_DAY_AF = 1.98347
MIN_DAYS = 330


# --- the ADWR model with facility cells reset --------------------------------

def model_terms(rch, cls, zone, wells, active, fac: pd.DataFrame):
    """Stress table with constructed facility cells reset from 1993, plus the
    facility recharge above baseline per zone and year (both long tables)."""
    con = fac[fac.constructed]
    rr, cc = con.row.values, con.col.values
    base = rch[: 1985 - am.FIRST_YEAR][:, rr, cc].mean(axis=0)
    adj = rch.copy()
    i0 = ADWR_FIRST_YEAR - am.FIRST_YEAR
    adj[i0:, rr, cc] = base
    st = am.stresses(adj, cls, zone, wells, active)
    excess = np.clip(rch[:, rr, cc] - base, 0, None) * active[rr, cc]
    years = am.FIRST_YEAR + np.arange(rch.shape[0])
    ex = pd.DataFrame(excess, index=years).T.assign(zone=zone[rr, cc]).groupby("zone").sum().T
    ex = ex.stack().rename("af").reset_index().rename(columns={"level_0": "year"})
    return st, ex


def facility_recharge(excess: pd.DataFrame, phys: pd.DataFrame) -> pd.DataFrame:
    """ADWR constructed facility recharge split by the model's zone shares."""
    rows = []
    tot = phys.reindex(columns=CONSTRUCTED_KINDS, fill_value=0.0).sum(axis=1)
    for y, g in excess.groupby("year"):
        if y < ADWR_FIRST_YEAR:
            rows += [{"year": y, "zone": z, "af": a} for z, a in zip(g.zone, g.af)]
            continue
        sh = g.set_index("zone").af
        sh = sh / sh.sum() if sh.sum() > 0 else pd.Series(1 / len(sh), sh.index)
        rows += [{"year": y, "zone": z, "af": tot.get(y, 0.0) * s} for z, s in sh.items()]
    return pd.DataFrame(rows).assign(term="recharge_facility")


# --- submodels ----------------------------------------------------------------

def _loo_rmse(X, y):
    err = []
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        b, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        err.append(y[i] - X[i] @ b)
    return float(np.sqrt(np.mean(np.square(err))))


def natural_forms(w, s):
    """Candidate designs for channel recharge from winter (w) and summer (s) mm."""
    forms = {"linear": (lambda w, s: np.c_[np.ones_like(w), w, s], {})}
    for qw, qs in product((0.25, 0.5, 0.75), repeat=2):
        w0, s0 = float(np.quantile(w, qw)), float(np.quantile(s, qs))
        forms[f"threshold w>{w0:.0f} s>{s0:.0f}"] = (
            lambda w, s, w0=w0, s0=s0: np.c_[np.ones_like(w), np.clip(w - w0, 0, None),
                                             np.clip(s - s0, 0, None)], {"w0": w0, "s0": s0})
    return forms


def fit_choose(forms: dict, args_fit: tuple, y: np.ndarray):
    """Choose the form with the lowest leave one out error; refit on all years."""
    scores = {k: _loo_rmse(f(*args_fit), y) for k, (f, _) in forms.items()}
    best = min(scores, key=scores.get)
    f, extra = forms[best]
    b, *_ = np.linalg.lstsq(f(*args_fit), y, rcond=None)
    return {"form": best, "coef": b.tolist(), "loo_rmse": scores[best], "extra": extra,
            "scores": scores, "design": f}


def fit_natural(channel: pd.DataFrame, climate: pd.DataFrame, years=(1940, 2010)) -> dict:
    """Per zone channel recharge submodel. channel: year, zone, af. climate: seasonal."""
    out = {}
    for z in zones.ZONES:
        c = climate[climate.zone == z].set_index("model_year")
        y = channel[channel.zone == z].set_index("year").af
        idx = y.index.intersection(c.index)
        idx = idx[(idx >= years[0]) & (idx <= years[1])]
        w, s = c.loc[idx, "winter_ppt"].values, c.loc[idx, "summer_ppt"].values
        fit = fit_choose(natural_forms(w, s), (w, s), y.loc[idx].values)
        fit["r2"] = float(1 - fit["loo_rmse"] ** 2 / np.var(y.loc[idx].values))
        fit["n"] = len(idx)
        out[z] = fit
    return out


def predict_natural(fits: dict, climate: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for z, f in fits.items():
        c = climate[climate.zone == z]
        v = f["design"](c.winter_ppt.values, c.summer_ppt.values) @ np.array(f["coef"])
        rows.append(pd.DataFrame({"year": c.model_year.values, "zone": z,
                                  "term": "recharge_channel", "af": np.clip(v, 0, None)}))
    return pd.concat(rows, ignore_index=True)


def gage_annual(rdb: Path) -> pd.DataFrame:
    """Annual flow (acre feet) per model year at each gage, years with >= 330 days."""
    rows = [l.split("\t") for l in Path(rdb).read_text().split("\n") if l.startswith("USGS")]
    d = pd.DataFrame([x[:4] for x in rows], columns=["agency", "site", "date", "q"])
    d = d[d.site.isin(GAGES)]
    d["q"] = pd.to_numeric(d.q, errors="coerce")
    d["date"] = pd.to_datetime(d.date)
    d["model_year"] = d.date.dt.year + (d.date.dt.month >= 11).astype(int)
    a = d.groupby(["site", "model_year"]).q.agg(["mean", "count"]).reset_index()
    a = a[a["count"] >= MIN_DAYS]
    a["af"] = a["mean"] * CFS_DAY_AF * 365.25
    return a.pivot(index="model_year", columns="site", values="af").rename(columns=GAGES)


def effluent_forms():
    return {
        "cortaro": (lambda c, t: np.c_[np.ones_like(c), c], {}),
        "cortaro and trico": (lambda c, t: np.c_[np.ones_like(c), c, t], {}),
        "loss cortaro to trico": (lambda c, t: np.c_[np.ones_like(c), c - t], {}),
    }


def fit_effluent(eff: pd.Series, gages: pd.DataFrame, last=2010) -> dict:
    g = gages.dropna(subset=["cortaro", "trico"])
    idx = eff.index.intersection(g.index)
    idx = idx[idx <= last]
    c, t = g.loc[idx, "cortaro"].values, g.loc[idx, "trico"].values
    fit = fit_choose(effluent_forms(), (c, t), eff.loc[idx].values)
    fit["r2"] = float(1 - fit["loo_rmse"] ** 2 / np.var(eff.loc[idx].values))
    fit["years"] = [int(idx.min()), int(idx.max())]
    return fit


def predict_effluent(fit: dict, gages: pd.DataFrame) -> pd.Series:
    g = gages.dropna(subset=["cortaro", "trico"])
    v = fit["design"](g.cortaro.values, g.trico.values) @ np.array(fit["coef"])
    return pd.Series(np.clip(v, 0, None), index=g.index, name="af")


# --- revision 4: facility recharge counted twice in the effluent reach ----------

LSCRP = "LOWER SANTA CRUZ REPLENISHMENT PROJECT USF"


def double_counted_cells(rch, cls, fac: pd.DataFrame, active, facility=LSCRP,
                         years=(ADWR_FIRST_YEAR, 2010), r_min=0.99) -> list:
    """Effluent reach cells outside every constructed facility outline whose
    recharge over `years` follows the cells of `facility` (correlation above
    r_min). ADWR spread the Lower Santa Cruz Replenishment Project, which stores
    CAP water beside the channel near Marana, over a block of four cells, two
    of them outside its outline, so from 1993 those two carry facility water
    that ADWR's accounting already counts (revision 4, December 8, 2026)."""
    i0, i1 = years[0] - am.FIRST_YEAR, years[1] - am.FIRST_YEAR + 1
    con = set(zip(fac[fac.constructed].row, fac[fac.constructed].col))
    f = fac[fac.name == facility]
    refs = [rch[i0:i1, r_, c_] for r_, c_ in zip(f.row, f.col)]
    reach = (cls == "effluent_reach") & active
    out = []
    for r_, c_ in zip(*np.where(reach)):
        s = rch[i0:i1, r_, c_]
        if (r_, c_) in con or s.std() == 0:
            continue
        if any(np.corrcoef(s, x)[0, 1] > r_min for x in refs if x.std() > 0):
            out.append((int(r_), int(c_)))
    return out


def double_counted_af(rch, cells: list) -> pd.Series:
    """Recharge in the double counted cells per model year, zero before 1993."""
    years = am.FIRST_YEAR + np.arange(rch.shape[0])
    v = sum(rch[:, r_, c_] for r_, c_ in cells) if cells else np.zeros(len(years))
    out = pd.Series(np.asarray(v, float), index=years, name="af")
    out[out.index < ADWR_FIRST_YEAR] = 0.0
    return out


def remove_double_count(st: pd.DataFrame, dbl: pd.Series) -> pd.DataFrame:
    """The stress table with the double counted recharge taken out of the river
    zone's effluent reach term."""
    out = st.copy()
    m = (out.term == "recharge_effluent_reach") & (out.zone == "river")
    out.loc[m, "af"] = out.loc[m, "af"].values - dbl.reindex(out.loc[m, "year"]).fillna(0).values
    return out


# --- assembly -----------------------------------------------------------------

def assemble(st_adj: pd.DataFrame, fac_rch: pd.DataFrame, nat: pd.DataFrame,
             eff_pred: pd.Series, last=2010) -> pd.DataFrame:
    """Long table year, zone, term, af for the three zones and '' (rest of model)."""
    st = st_adj[st_adj.year <= last].copy()
    keep = st[st.term.str.startswith("pumping_") | st.term.isin(
        ["recharge_mountain_front", "recharge_incidental", "underflow_in"])]
    pump = (keep[keep.term.str.startswith("pumping_")].groupby(["year", "zone"]).af.sum()
            .rename("af").reset_index().assign(term="pumping"))
    other = keep[~keep.term.str.startswith("pumping_")]
    eff_model = st[(st.term == "recharge_effluent_reach") & (st.zone == "river")].set_index("year").af
    eff = eff_model.copy()
    common = eff.index.intersection(eff_pred.index)
    eff.loc[common] = eff_pred.loc[common]
    effs = pd.DataFrame({"year": eff.index, "zone": "river", "term": "recharge_effluent_reach",
                         "af": eff.values, "source": np.where(eff.index.isin(common), "gage", "model")})
    chan_out = st[(st.term == "recharge_channel") & (st.zone == "")]
    nat = pd.concat([nat[nat.year <= last], chan_out], ignore_index=True)
    fac = fac_rch[fac_rch.year <= last]
    out = pd.concat([pump, other, nat, fac, effs], ignore_index=True)
    out["source"] = out.source.fillna("model")
    return out[["year", "zone", "term", "af", "source"]].sort_values(["year", "zone", "term"])


def load_facilities(geojson: Path) -> list:
    return json.loads(Path(geojson).read_text())["features"]


def physical(dashboard_csv: Path) -> pd.DataFrame:
    return r.physical_storage(r.load_dashboard(dashboard_csv))


def cap_model_share(rch, fac: pd.DataFrame, zone, active, year=2010) -> pd.Series:
    """Zone split of the ADWR model's recharge above baseline at the five CAP
    facilities in one year, the starting point for the 2011 to 2014 shares."""
    c = fac[fac.name.isin(r.CAP_FACILITY_CODES.values())]
    rr, cc = c.row.values, c.col.values
    base = rch[: 1985 - am.FIRST_YEAR][:, rr, cc].mean(axis=0)
    ex = np.clip(rch[year - am.FIRST_YEAR][rr, cc] - base, 0, None) * active[rr, cc]
    s = pd.Series(ex, index=zone[rr, cc]).groupby(level=0).sum()
    return s / s.sum()


# --- test years, 2011 to 2024 (ticket 07) ---------------------------------------

def facility_recharge_test(phys_ext: pd.DataFrame, cap_shares: pd.DataFrame,
                           eff_shares: pd.Series, years=range(2011, 2025)) -> pd.DataFrame:
    """ADWR constructed facility storage split by zone for the test years.

    CAP by each year's CAP split, constructed effluent by permitted volume of
    active facilities, surface water (Marana High Plains) to the river zone.
    Managed effluent is inside the effluent reach term and is not added.
    """
    rows = []
    for y in years:
        p = phys_ext.loc[y]
        for z, s in cap_shares.loc[y].items():
            rows.append((y, z, p.get("cap_constructed", 0.0) * s))
        for z, s in eff_shares.items():
            rows.append((y, z, p.get("effluent_constructed", 0.0) * s))
        rows.append((y, "river", p.get("surface_water_constructed", 0.0)))
    d = pd.DataFrame(rows, columns=["year", "zone", "af"])
    return d.groupby(["year", "zone"], as_index=False).af.sum().assign(term="recharge_facility")


def assemble_test(st03: pd.DataFrame, fac_test: pd.DataFrame, nat: pd.DataFrame,
                  eff_pred: pd.Series, calib: pd.DataFrame, years=range(2011, 2025)) -> pd.DataFrame:
    """Test year inputs in the same long form as assemble().

    st03: ticket 03 series (pumping by sector, incidental recharge by sector).
    calib: the 1940 to 2010 inputs, for mountain front recharge and underflow,
    which are held at their 2010 values.
    """
    y0, y1 = min(years), max(years)
    t = st03[st03.year.between(y0, y1)]
    pump = (t[t.term.str.startswith("pumping_")].groupby(["year", "zone"]).af.sum()
            .rename("af").reset_index().assign(term="pumping", source="adwr"))
    inc = (t[t.term.str.startswith("recharge_incidental_")].groupby(["year", "zone"]).af.sum()
           .rename("af").reset_index().assign(term="recharge_incidental", source="adwr"))
    held = calib[(calib.year == 2010) & calib.term.isin(["recharge_mountain_front", "underflow_in"])]
    held = pd.concat([held.assign(year=y) for y in years]).assign(source="held at 2010")
    natt = nat[nat.year.between(y0, y1)].assign(source="prism submodel")
    eff = pd.DataFrame({"year": list(years), "zone": "river", "term": "recharge_effluent_reach",
                        "af": eff_pred.reindex(list(years)).values, "source": "gage submodel"})
    if eff.af.isna().any():
        raise ValueError(f"no gage data for {eff.year[eff.af.isna()].tolist()}")
    fac = fac_test.assign(source="adwr and cap")
    out = pd.concat([pump, inc, held, natt, eff, fac], ignore_index=True)
    return out[["year", "zone", "term", "af", "source"]].sort_values(["year", "zone", "term"])
