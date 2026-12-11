"""Wildfire development: negative binomial on 2 km cells and years (results, sec:firecities).

Each row is a cell and a year in a design or development city. The count of
fires of at least 10 acres starting in the cell has a log link, the log of the
cell's area as an offset, a constant per city and shared slopes on cell inputs
(housing next to wildland and other housing per km2, share of wildland
vegetation) and city-year climate (winter rain over the city's mean, fire
season indices less the city's mean). Scored by leaving out each city in turn
with the two measures of the sealed final check: yearly change in the city's
fire rate against no change, and the 1992 to 2024 fires per cell against
spreading them evenly by area (Poisson deviance).

    python -m pipeline.fire_dev_model
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from pipeline import fire_data as F
from pipeline import fire_dev_data as D

PER_KM2 = 1000.0


def panel(fire_file: str = "fires.csv", groups=D.OPEN_GROUPS) -> pd.DataFrame:
    keep = set(D.areas(groups))
    cl = pd.read_csv(D.DEV / "cells.csv")
    cl = cl[cl.city.isin(keep)]
    h = pd.read_csv(D.DEV / "cell_housing.csv")
    land = pd.read_csv(D.DEV / "cell_land.csv")
    clim = pd.read_csv(D.DEV / "climate.csv")
    fires = pd.read_csv(D.DEV / fire_file)
    key = ["city", "ix", "iy"]
    cl = cl.merge(h, on=key, how="left").merge(land, on=key, how="left")
    classes = D.DEV / "cell_classes.csv"
    if classes.exists():
        cl = cl.merge(pd.read_csv(classes), on=key, how="left")
    cl = cl.fillna(0.0)
    years = np.array(list(F.YEARS))
    rows = []
    for d in ("wui", "other"):
        vals = cl[[f"{d}{y}" for y in F.DECADES]].values
        cl[f"_{d}"] = list(np.array([np.interp(years, F.DECADES, v) for v in vals]))
    n = len(years)
    p = pd.DataFrame({
        "city": np.repeat(cl.city.values, n), "ix": np.repeat(cl.ix.values, n), "iy": np.repeat(cl.iy.values, n),
        "km2": np.repeat(cl.km2.values, n), "wild": np.repeat(cl.wild.values, n),
        "desert": np.repeat(cl.desert.values, n), "elev": np.repeat(cl.elev.values, n),
        "year": np.tile(years, len(cl)),
        **{k: np.repeat(cl[k].values, n) for k in D.LAND_GROUPS if k in cl},
        "wui": np.concatenate(cl._wui.values), "other": np.concatenate(cl._other.values)})
    cnt = fires.groupby(key + ["year"]).size().rename("fires").reset_index()
    p = p.merge(cnt, on=key + ["year"], how="left").fillna({"fires": 0.0})
    cm = clim.groupby("city")[["winter_pr", "erc", "vpd"]].transform("mean")
    clim["log_rain"] = np.log(clim.winter_pr / cm.winter_pr)
    clim["derc"] = clim.erc - cm.erc
    clim["dvpd"] = clim.vpd - cm.vpd
    p = p.merge(clim[["city", "year", "log_rain", "derc", "dvpd", "winter_pr", "erc", "vpd", "t"]],
                on=["city", "year"])
    p["log_wui"] = np.log1p(p.wui / p.km2)
    p["log_other"] = np.log1p(p.other / p.km2)
    p["offset"] = np.log(p.km2)
    if "shrub" in p:
        p["fuel"] = p.shrub + p.grass
        p["rain_x_fuel"] = p.log_rain * p.fuel
        p["elev_km"] = p.elev / 1000.0
        p["elev_km2"] = p.elev_km ** 2
    return p.reset_index(drop=True)


def _irls(X, y, off, alpha, b=None, iters=100):
    b = np.zeros(X.shape[1]) if b is None else b.copy()
    for _ in range(iters):
        eta = np.clip(X @ b + off, -30, 30)
        mu = np.exp(eta)
        w = mu / (1 + alpha * mu)
        z = eta - off + (y - mu) / mu
        nb = np.linalg.solve(X.T @ (w[:, None] * X) + 1e-9 * np.eye(X.shape[1]), X.T @ (w * z))
        if np.max(np.abs(nb - b)) < 1e-8:
            return nb
        b = nb
    return b


def _ll(y, mu, alpha):
    r = 1.0 / alpha
    return float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu))
                        + y * np.log(mu / (r + mu))))


def negbin(X, y, off, clusters):
    """NB2 by maximum likelihood; coefficients, covariance robust to clustering, alpha."""
    cache = {}

    def nll(la):
        b = _irls(X, y, off, np.exp(la), cache.get("b"))
        cache["b"] = b
        return -_ll(y, np.exp(np.clip(X @ b + off, -30, 30)), np.exp(la))
    la = minimize_scalar(nll, bounds=(-6, 4), method="bounded", options={"xatol": 1e-3}).x
    alpha = float(np.exp(la))
    b = _irls(X, y, off, alpha, cache.get("b"))
    mu = np.exp(np.clip(X @ b + off, -30, 30))
    w = mu / (1 + alpha * mu)
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    sc = X * ((y - mu) / (1 + alpha * mu))[:, None]
    g = pd.DataFrame(sc).groupby(clusters).sum().values
    return b, bread @ (g.T @ g) @ bread, alpha


def design(p, slopes, cities):
    d = np.column_stack([(p.city == c).values.astype(float) for c in cities])
    return np.column_stack([d] + [p[s].values for s in slopes]) if slopes else d


def fit(p, slopes):
    cities = sorted(p.city.unique())
    clusters = (p.city + "|" + p.year.astype(str)).values
    b, V, alpha = negbin(design(p, slopes, cities), p.fires.values, p.offset.values, clusters)
    k = len(cities)
    return {"const": dict(zip(cities, b[:k])), "beta": dict(zip(slopes, b[k:])),
            "se": dict(zip(slopes, np.sqrt(np.diag(V))[k:])), "alpha": alpha}


def predict_city(g: pd.DataFrame, beta: dict) -> np.ndarray:
    """Expected fires per row of one city, its constant set so the total matches its counted fires."""
    xb = sum(beta[s] * g[s].values for s in beta) + g.offset.values if beta else g.offset.values.copy()
    c = np.log(max(g.fires.sum(), 1e-9) / np.exp(xb).sum())
    return np.exp(c + xb)


def poisson_dev(y, mu):
    mu = np.maximum(mu, 1e-12)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.sum(t - (y - mu)))


def score_city(g: pd.DataFrame, mu: np.ndarray) -> dict:
    g = g.assign(mu=mu)
    area = g.groupby("year").km2.sum().iloc[0]
    yr = g.groupby("year")[["fires", "mu"]].sum() / area * PER_KM2
    oc, pc = yr.fires.diff().dropna(), yr.mu.diff().dropna()
    cells = g.groupby(["ix", "iy"]).agg(fires=("fires", "sum"), mu=("mu", "sum"), km2=("km2", "first"))
    even = cells.km2 / cells.km2.sum() * cells.fires.sum()
    return {"n_fires": int(g.fires.sum()),
            "sq_model": float(np.sum((oc - pc) ** 2)), "sq_nochange": float(np.sum(oc ** 2)), "n": len(oc),
            "dev_model": poisson_dev(cells.fires.values, cells.mu.values),
            "dev_even": poisson_dev(cells.fires.values, even.values)}


def loco(p: pd.DataFrame, slopes: list[str]) -> pd.DataFrame:
    out = []
    for city in sorted(p.city.unique()):
        m = fit(p[p.city != city], slopes)
        g = p[p.city == city]
        s = score_city(g, predict_city(g, m["beta"]))
        out.append({"city": city, **s, **{f"b_{k}": v for k, v in m["beta"].items()}})
    r = pd.DataFrame(out)
    r["rmse_model"] = np.sqrt(r.sq_model / r.n)
    r["rmse_nochange"] = np.sqrt(r.sq_nochange / r.n)
    r["yearly_beats"] = r.rmse_model < r.rmse_nochange
    r["spatial_beats"] = r.dev_model < r.dev_even
    return r


def summary(r: pd.DataFrame) -> str:
    pooled = np.sqrt(r.sq_model.sum() / r.n.sum()), np.sqrt(r.sq_nochange.sum() / r.n.sum())
    return (f"yearly beats {int(r.yearly_beats.sum())}/{len(r)} pooled {pooled[0]:.3f} vs {pooled[1]:.3f}; "
            f"spatial beats {int(r.spatial_beats.sum())}/{len(r)}")


if __name__ == "__main__":
    p = panel()
    print(p.groupby("city").agg(fires=("fires", "sum"), cells=("km2", "size")).assign(cells=lambda d: d.cells // 33))
    for name, sl, filt in [("all cells", ["log_wui", "log_other", "wild", "log_rain", "derc"], None),
                           ("desert cells", ["log_wui", "log_other", "wild", "log_rain", "derc"], "desert")]:
        q = p if filt is None else p[p.desert >= 0.5]
        m = fit(q, sl)
        print(name, {k: (round(m["beta"][k], 3), round(m["se"][k], 3)) for k in sl}, "alpha", round(m["alpha"], 2))
        r = loco(q, sl)
        print(r[["city", "n_fires", "rmse_model", "rmse_nochange", "dev_model", "dev_even"]].round(3).to_string())
        print(summary(r))


# ---- additive land model: each land type burns at its own rate per km2 ----
from scipy.optimize import minimize  # noqa: E402

LAND = ["developed", "developed_open", "barren", "forest", "shrub", "grass", "crops", "wetland"]
REF = "shrub"


def _parts(p, slopes, cities):
    D = np.column_stack([(p.city == c).values.astype(float) for c in cities])
    X = np.column_stack([p[s].values for s in slopes]) if slopes else np.zeros((len(p), 0))
    A = np.column_stack([p[k].values * p.km2.values for k in LAND]) + 1e-12
    return D, X, A


def _eta(theta, D, X, A, nd, nx):
    c, b, lr = theta[:nd], theta[nd:nd + nx], theta[nd + nx:]
    lr_full = np.insert(lr, LAND.index(REF), 0.0)
    r = np.exp(lr_full)
    land = A @ r
    return D @ c + X @ b + np.log(land), r, land


def _grad_rows(theta, D, X, A, nd, nx):
    """d eta / d theta per row (rows x params)."""
    eta, r, land = _eta(theta, D, X, A, nd, nx)
    share = A * r / land[:, None]
    share = np.delete(share, LAND.index(REF), axis=1)
    return eta, np.column_stack([D, X, share])


def fit_additive(p, slopes, alpha=None):
    cities = sorted(p.city.unique())
    D, X, A = _parts(p, slopes, cities)
    nd, nx = D.shape[1], X.shape[1]
    y = p.fires.values
    theta = np.zeros(nd + nx + len(LAND) - 1)
    theta[:nd] = np.log(np.maximum(p.groupby("city").fires.sum().reindex(cities).values, 0.5)
                        / p.groupby("city").km2.sum().reindex(cities).values)

    def nll_grad(th, a):
        eta, G = _grad_rows(th, D, X, A, nd, nx)
        mu = np.exp(np.clip(eta, -30, 30))
        ll = _ll(y, mu, a)
        g = G.T @ ((y - mu) / (1 + a * mu))
        return -ll, -g

    def fit_theta(a, th0):
        return minimize(nll_grad, th0, args=(a,), jac=True, method="L-BFGS-B",
                        options={"maxiter": 2000, "gtol": 1e-7}).x

    state = {"th": theta}

    def prof(la):
        th = fit_theta(np.exp(la), state["th"])
        state["th"] = th
        return nll_grad(th, np.exp(la))[0]
    if alpha is None:
        la = minimize_scalar(prof, bounds=(-4, 4), method="bounded", options={"xatol": 1e-2}).x
        alpha = float(np.exp(la))
    th = fit_theta(alpha, state["th"])
    eta, G = _grad_rows(th, D, X, A, nd, nx)
    mu = np.exp(np.clip(eta, -30, 30))
    w = mu / (1 + alpha * mu)
    bread = np.linalg.pinv(G.T @ (w[:, None] * G))
    sc = G * ((y - mu) / (1 + alpha * mu))[:, None]
    clusters = (p.city + "|" + p.year.astype(str)).values
    gsum = pd.DataFrame(sc).groupby(clusters).sum().values
    se = np.sqrt(np.diag(bread @ (gsum.T @ gsum) @ bread))
    lr = np.insert(th[nd + nx:], LAND.index(REF), 0.0)
    return {"const": dict(zip(cities, th[:nd])), "beta": dict(zip(slopes, th[nd:nd + nx])),
            "se": dict(zip(slopes, se[nd:nd + nx])), "rates": dict(zip(LAND, np.exp(lr))),
            "rate_se": dict(zip([k for k in LAND if k != REF], se[nd + nx:])), "alpha": alpha}


def predict_additive(g, m):
    xb = sum(m["beta"][s] * g[s].values for s in m["beta"]) if m["beta"] else np.zeros(len(g))
    land = sum(m["rates"][k] * g[k].values * g.km2.values for k in LAND) + 1e-12
    eta = xb + np.log(land)
    c = np.log(max(g.fires.sum(), 1e-9) / np.exp(eta).sum())
    return np.exp(c + eta)


def loco_store(p, slopes, fitter=fit_additive, predictor=predict_additive):
    store = {}
    for city in sorted(p.city.unique()):
        m = fitter(p[p.city != city], slopes)
        g = p[p.city == city][["ix", "iy", "year", "km2", "fires"]].copy()
        g["mu"] = predictor(p[p.city == city], m)
        store[city] = g
    return store


def evaluate(store, lam=1.0, shrink=1.0):
    rows = []
    for c, g in store.items():
        cells = g.groupby(["ix", "iy"]).agg(fires=("fires", "sum"), mu=("mu", "sum"), km2=("km2", "first"))
        even = cells.km2 / cells.km2.sum() * cells.fires.sum()
        mix = lam * cells.mu + (1 - lam) * even
        area = g.groupby("year").km2.sum().iloc[0]
        yr = g.groupby("year")[["fires", "mu"]].sum() / area * PER_KM2
        pr = yr.mu.mean() + shrink * (yr.mu - yr.mu.mean())
        oc, pc = yr.fires.diff().dropna(), pr.diff().dropna()
        rows.append({"city": c, "fires": int(g.fires.sum()), "n": len(oc),
                     "sq_model": float(((oc - pc) ** 2).sum()), "sq_nochange": float((oc ** 2).sum()),
                     "dev_model": poisson_dev(cells.fires.values, mix.values),
                     "dev_even": poisson_dev(cells.fires.values, even.values)})
    r = pd.DataFrame(rows)
    r["rmse_model"], r["rmse_nochange"] = np.sqrt(r.sq_model / r.n), np.sqrt(r.sq_nochange / r.n)
    r["yearly_beats"], r["spatial_beats"] = r.rmse_model < r.rmse_nochange, r.dev_model < r.dev_even
    return r


# ---- winter rain acts on the fine fuel land (scrub and grass) separately from the rest ----
FINE = ["shrub", "grass"]


def _eta2(theta, D, X, A, lr, nd, nx, lo=None):
    lo = lr if lo is None else lo
    c, b = theta[:nd], theta[nd:nd + nx]
    bF, bO = theta[nd + nx], theta[nd + nx + 1]
    lrates = np.insert(theta[nd + nx + 2:], LAND.index(REF), 0.0)
    r = np.exp(lrates)
    fine = np.array([k in FINE for k in LAND])
    eF, eO = np.exp(bF * lr), np.exp(bO * lo)
    parts = A * r                       # rows x land
    SF, SO = parts[:, fine].sum(1) * eF, parts[:, ~fine].sum(1) * eO
    tot = SF + SO + 1e-12
    eta = D @ c + X @ b + np.log(tot)
    mult = np.where(fine[None, :], eF[:, None], eO[:, None])
    dland = np.delete(parts * mult / tot[:, None], LAND.index(REF), axis=1)
    G = np.column_stack([D, X, lr * SF / tot, lo * SO / tot, dland])
    return eta, G


def fit_additive2(p, slopes, alpha=None, other="log_rain"):
    cities = sorted(p.city.unique())
    D, X, A = _parts(p, slopes, cities)
    lr = p.log_rain.values
    lo = p[other].values
    nd, nx = D.shape[1], X.shape[1]
    y = p.fires.values
    theta = np.zeros(nd + nx + 2 + len(LAND) - 1)
    theta[:nd] = np.log(np.maximum(p.groupby("city").fires.sum().reindex(cities).values, 0.5)
                        / p.groupby("city").km2.sum().reindex(cities).values)

    def nll_grad(th, a):
        eta, G = _eta2(th, D, X, A, lr, nd, nx, lo)
        mu = np.exp(np.clip(eta, -30, 30))
        return -_ll(y, mu, a), -(G.T @ ((y - mu) / (1 + a * mu)))

    def fit_theta(a, th0):
        return minimize(nll_grad, th0, args=(a,), jac=True, method="L-BFGS-B",
                        options={"maxiter": 3000, "gtol": 1e-7}).x
    state = {"th": theta}

    def prof(la):
        state["th"] = fit_theta(np.exp(la), state["th"])
        return nll_grad(state["th"], np.exp(la))[0]
    if alpha is None:
        alpha = float(np.exp(minimize_scalar(prof, bounds=(-4, 4), method="bounded", options={"xatol": 1e-2}).x))
    th = fit_theta(alpha, state["th"])
    eta, G = _eta2(th, D, X, A, lr, nd, nx, lo)
    mu = np.exp(np.clip(eta, -30, 30))
    w = mu / (1 + alpha * mu)
    bread = np.linalg.pinv(G.T @ (w[:, None] * G))
    sc = G * ((y - mu) / (1 + alpha * mu))[:, None]
    gsum = pd.DataFrame(sc).groupby((p.city + "|" + p.year.astype(str)).values).sum().values
    se = np.sqrt(np.diag(bread @ (gsum.T @ gsum) @ bread))
    lrates = np.insert(th[nd + nx + 2:], LAND.index(REF), 0.0)
    names = slopes + ["rain_fine", "rain_other"]
    return {"const": dict(zip(cities, th[:nd])), "beta": dict(zip(slopes, th[nd:nd + nx])),
            "rain": {"fine": th[nd + nx], "other": th[nd + nx + 1]}, "other_driver": other,
            "se": dict(zip(names, se[nd:nd + nx + 2])), "rates": dict(zip(LAND, np.exp(lrates))), "alpha": alpha}


def predict_additive2(g, m, rain_scale=1.0):
    xb = sum(m["beta"][s] * g[s].values for s in m["beta"]) if m["beta"] else np.zeros(len(g))
    lr = g.log_rain.values * rain_scale
    fine = sum(m["rates"][k] * g[k].values for k in FINE) * np.exp(m["rain"]["fine"] * lr)
    lo = g[m.get("other_driver", "log_rain")].values * (rain_scale if m.get("other_driver", "log_rain") == "log_rain" else 1.0)
    other = sum(m["rates"][k] * g[k].values for k in LAND if k not in FINE) * np.exp(m["rain"]["other"] * lo)
    eta = xb + np.log((fine + other) * g.km2.values + 1e-12)
    c = np.log(max(g.fires.sum(), 1e-9) / np.exp(eta).sum())
    return np.exp(c + eta)
