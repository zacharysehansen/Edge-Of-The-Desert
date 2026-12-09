"""Three zone annual groundwater budget and its calibration (ticket 06).

State: H_z, the change in water level of zone z since the start of 1940, in
feet. Each model year t (November to October):

    dS_z = inputs_z(t) - pumping_z(t) + sum of flows into z - sum of flows out
           + n_z
    dH_z = dS_z / (Sy_z * A_z)

Flows (acre feet per year) join each pair of zones and each zone to the rest
of the model area, which is held at its 1940 level:

    Q_ij = q_ij + k_ij * (H_i - H_j)          (H of the rest = 0)

Revisions 1 to 6 set q_ij from the ADWR model: at that model's mean 1985 to
2010 head difference the flow equals its mean 1985 to 2010 simulated flow. From
the seventh revision on q_ij = 0 (setup_from_inputs with flows=None), so the
budget uses no output of ADWR's model: a steady flow adds a fixed amount to one
zone and takes it from another, which the constants n_z carry. The two give
the same fit unless a constant reaches +-N_MAX (checked December 8, 2026; it
did in revisions 1, 2 and 6). Calibration fits k_ij >= 0 (how strongly a flow answers to the head
difference), the specific yield Sy_z within its bounds, and a constant n_z per
zone for terms the budget does not carry. Flows are explicit in H at the start
of the year, so mass balance holds exactly: the sum of the terms equals dS.

Observed yearly change in a zone is a calendar year difference of median levels,
mostly measured from November to February. The simulated counterpart weights
the budget years by when the wells were measured (measurement_weights).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from pipeline import zones

ZONES = list(zones.ZONES)  # recharge, urban, river
LINKS = [("recharge", "urban"), ("recharge", "river"), ("urban", "river"),
         ("recharge", ""), ("urban", ""), ("river", "")]
CAL = (1985, 2010)
SY_MAX = 0.27  # gravity, Pool and Anderson (2008)
STABILITY = 0.9  # k (1/(Sy A)_i + 1/(Sy A)_j) stays below this at the lowest Sy
N_MAX = 60000.0
ACRES_PER_KM2 = 247.105


@dataclass
class Setup:
    years: np.ndarray                 # model years, first = 1940
    net: np.ndarray                   # (years, 3) inputs minus pumping, af
    area_acres: np.ndarray            # (3,)
    q_anchor: dict                    # link -> (mean flow af, mean head difference ft)
    sy_bounds: np.ndarray             # (3, 2)
    weights: np.ndarray               # (3, 3) per zone: weights on dH(t-1), dH(t), dH(t+1)
    terms: pd.DataFrame = field(repr=False, default=None)


@dataclass
class Params:
    sy: np.ndarray
    k: np.ndarray
    n: np.ndarray

    def vector(self):
        return np.r_[self.sy, self.k, self.n]

    @staticmethod
    def from_vector(v):
        return Params(np.asarray(v[:3]), np.asarray(v[3:9]), np.asarray(v[9:12]))


def setup_from_inputs(inputs: pd.DataFrame, area_km2: dict, flows: pd.DataFrame | None,
                      heads: pd.DataFrame | None, sy_table: pd.DataFrame, weights: dict) -> Setup:
    """inputs: year, zone, term, af. sy_table: ticket 02.

    flows/heads: ADWR model output setting the steady part of each flow, as in
    revisions 1 to 6; None for zero (seventh revision on)."""
    x = inputs[inputs.zone.isin(ZONES)]
    sign = np.where(x.term == "pumping", -1.0, 1.0)
    net = (x.assign(v=x.af * sign).pivot_table(index="year", columns="zone", values="v",
                                               aggfunc="sum").reindex(columns=ZONES).fillna(0.0))
    if flows is None:
        anchor = {link: (0.0, 0.0) for link in LINKS}
    else:
        anchor = _adwr_anchor(flows, heads)
    syb = np.array([[sy_table.set_index("zone").loc[z, "p10"], SY_MAX] for z in ZONES])
    w = np.array([weights[z] for z in ZONES])
    return Setup(years=net.index.values, net=net.values,
                 area_acres=np.array([area_km2[z] * ACRES_PER_KM2 for z in ZONES]),
                 q_anchor=anchor, sy_bounds=syb, weights=w, terms=inputs)


def _adwr_anchor(flows: pd.DataFrame, heads: pd.DataFrame) -> dict:
    h = heads.pivot(index="year", columns="zone", values="head_ft")
    dh = h - h.loc[h.index.min()]
    in_cal = (dh.index >= CAL[0]) & (dh.index <= CAL[1])
    anchor = {}
    for a, b in LINKS:
        f = flows[(flows["from"] == a) & (flows["to"] == b)].set_index("year").af
        # the rest of the model area is held at its 1940 level in the budget,
        # so links to it use the zone's own change
        d = dh[a] - dh[b] if b else dh[a]
        anchor[(a, b)] = (float(f[f.index.isin(dh.index[in_cal])].mean()), float(d[in_cal].mean()))
    return anchor


def run(s: Setup, p: Params, net: np.ndarray | None = None, years: np.ndarray | None = None,
        h0: np.ndarray | None = None):
    """Step the budget. Returns H at year ends (years, 3), dH, dS and the flows.

    h0 is H at the start of the first year (zero, the 1940 level, by default)."""
    net = s.net if net is None else net
    years = s.years if years is None else years
    zi = {z: i for i, z in enumerate(ZONES)}
    n_y = len(years)
    H = np.zeros(3) if h0 is None else np.asarray(h0, float).copy()
    out_H, out_dH, out_dS = np.zeros((n_y, 3)), np.zeros((n_y, 3)), np.zeros((n_y, 3))
    out_Q = np.zeros((n_y, len(LINKS)))
    store = p.sy * s.area_acres
    for t in range(n_y):
        flow_in = np.zeros(3)
        for li, (a, b) in enumerate(LINKS):
            qbar, dbar = s.q_anchor[(a, b)]
            d = H[zi[a]] - (H[zi[b]] if b else 0.0)
            q = qbar + p.k[li] * (d - dbar)
            out_Q[t, li] = q
            flow_in[zi[a]] -= q
            if b:
                flow_in[zi[b]] += q
        dS = net[t] + flow_in + p.n
        dH = dS / store
        H = H + dH
        out_H[t], out_dH[t], out_dS[t] = H, dH, dS
    return {"years": years, "H": out_H, "dH": out_dH, "dS": out_dS, "Q": out_Q}


def observed_equivalent(s: Setup, dH: np.ndarray) -> np.ndarray:
    """Simulated calendar year change of median measured level, per zone."""
    prev = np.vstack([dH[:1], dH[:-1]])
    nxt = np.vstack([dH[1:], dH[-1:]])
    w = s.weights
    return w[:, 0] * prev + w[:, 1] * dH + w[:, 2] * nxt


def measurement_weights(months: pd.Series) -> tuple:
    """Weights on dH(t-1), dH(t), dH(t+1) for a calendar year change of levels.

    A level measured in calendar month m of year t sits a fraction of the way
    through a model year: model year t for January to October (fraction
    (m + 1.5) / 12, mid month), model year t + 1 for November and December
    (fraction (m - 10.5) / 12). With p_m the share of measurements in month m,
    the year's level is H_end(t-1) + alpha dH(t) + beta dH(t+1), and the change
    from year t-1 to t is (1 - alpha) dH(t-1) + (alpha - beta) dH(t) + beta dH(t+1).
    """
    p = months.value_counts(normalize=True).reindex(range(1, 13), fill_value=0.0)
    alpha = sum(p[m] * (m + 1.5) / 12 for m in range(1, 11)) + p[11] + p[12]
    beta = p[11] * 0.5 / 12 + p[12] * 1.5 / 12
    return (1 - alpha, alpha - beta, beta)


def residuals(v, s: Setup, obs: np.ndarray, mask: np.ndarray, scale: np.ndarray):
    r = run(s, Params.from_vector(v))
    sim = observed_equivalent(s, r["dH"])
    return ((sim - obs) / scale)[mask]


def calibration_targets(s: Setup, levels: pd.DataFrame):
    """Observed yearly change per zone on the budget's years; only 1985 to 2010.

    Any later year is dropped here, before anything else sees the table, so the
    calibration cannot read a test year.
    """
    lv = levels[(levels.year >= CAL[0]) & (levels.year <= CAL[1]) & ~levels.flagged]
    obs = (lv.pivot(index="year", columns="zone", values="median_rise_ft")
           .reindex(index=s.years, columns=ZONES))
    mask = obs.notna().values
    scale = np.nanstd(obs.values, axis=0)
    return np.nan_to_num(obs.values), mask, scale


def k_max(s: Setup) -> np.ndarray:
    """Largest k per link for which the explicit yearly step stays stable."""
    store = s.sy_bounds[:, 0] * s.area_acres
    zi = {z: i for i, z in enumerate(ZONES)}
    return np.array([STABILITY / (1 / store[zi[a]] + (1 / store[zi[b]] if b else 0.0))
                     for a, b in LINKS])


def calibrate(s: Setup, levels: pd.DataFrame, sy0: np.ndarray, k_fixed: np.ndarray | None = None,
              hold: dict | None = None):
    """Fit Sy, k and n; with k_fixed (revised budget) k is held and only Sy and n are fitted.

    hold maps a parameter name from names() to a value it is held at while the
    others are fitted (sixth revision: k_urban_river)."""
    if k_fixed is not None:
        return _calibrate_fixed_k(s, levels, sy0, np.asarray(k_fixed, float))
    obs, mask, scale = calibration_targets(s, levels)
    x0 = np.r_[np.clip(sy0, s.sy_bounds[:, 0], s.sy_bounds[:, 1]), np.full(6, 100.0), np.zeros(3)]
    lo = np.r_[s.sy_bounds[:, 0], np.zeros(6), np.full(3, -N_MAX)]
    hi = np.r_[s.sy_bounds[:, 1], k_max(s), np.full(3, N_MAX)]
    for name, v in (hold or {}).items():
        i = names().index(name)
        lo[i], hi[i], x0[i] = v, v + max(abs(v), 1.0) * 1e-9, v
    fit = least_squares(residuals, x0, bounds=(lo, hi), args=(s, obs, mask, scale),
                        x_scale=np.r_[np.full(3, 0.05), np.full(6, 500.0), np.full(3, 5000.0)])
    p = Params.from_vector(fit.x)
    # approximate 95 percent ranges from the Jacobian; parameters on a bound get
    # the bound as one end
    J = fit.jac
    dof = max(mask.sum() - len(fit.x), 1)
    s2 = 2 * fit.cost / dof
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(fit.x), np.nan)
    lo95 = np.maximum(fit.x - 1.96 * se, lo)
    hi95 = np.minimum(fit.x + 1.96 * se, hi)
    return p, {"x": fit.x, "lo95": lo95, "hi95": hi95, "lo": lo, "hi": hi,
               "cost": fit.cost, "n_obs": int(mask.sum()), "status": fit.status,
               "message": fit.message}


def names():
    return ([f"sy_{z}" for z in ZONES] + [f"k_{a}_{b or 'rest'}" for a, b in LINKS]
            + [f"n_{z}" for z in ZONES])


def budget_table(s: Setup, p: Params) -> pd.DataFrame:
    """Every term per zone and year, in acre feet, with dS and dH."""
    r = run(s, p)
    rows = []
    zi = {z: i for i, z in enumerate(ZONES)}
    inp = s.terms[s.terms.zone.isin(ZONES)].groupby(["year", "zone", "term"]).af.sum()
    for t, y in enumerate(r["years"]):
        for z in ZONES:
            for term in ("pumping", "recharge_mountain_front", "recharge_channel",
                         "recharge_effluent_reach", "recharge_incidental", "recharge_facility",
                         "underflow_in"):
                v = inp.get((y, z, term), 0.0)
                rows.append((y, z, term, -v if term == "pumping" else v))
            for li, (a, b) in enumerate(LINKS):
                q = r["Q"][t, li]
                if z == a:
                    rows.append((y, z, f"flow_to_{b or 'rest'}", -q))
                elif z == b:
                    rows.append((y, z, f"flow_from_{a}", q))
            rows.append((y, z, "constant", p.n[zi[z]]))
    tab = pd.DataFrame(rows, columns=["year", "zone", "term", "af"])
    ds = pd.DataFrame({"year": np.repeat(r["years"], 3), "zone": ZONES * len(r["years"]),
                       "dS_af": r["dS"].ravel(), "dH_ft": r["dH"].ravel(), "H_ft": r["H"].ravel()})
    return tab, ds


def _calibrate_fixed_k(s: Setup, levels: pd.DataFrame, sy0: np.ndarray, k: np.ndarray):
    obs, mask, scale = calibration_targets(s, levels)
    lo = np.r_[s.sy_bounds[:, 0], np.full(3, -N_MAX)]
    hi = np.r_[s.sy_bounds[:, 1], np.full(3, N_MAX)]

    def full(v):
        return np.r_[v[:3], k, v[3:]]

    def res(v):
        return residuals(full(v), s, obs, mask, scale)

    x0 = np.r_[np.clip(sy0, lo[:3], hi[:3]), np.zeros(3)]
    fit = least_squares(res, x0, bounds=(lo, hi), x_scale=np.r_[np.full(3, 0.05), np.full(3, 5000.0)])
    dof = max(mask.sum() - len(fit.x), 1)
    s2 = 2 * fit.cost / dof
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(fit.jac.T @ fit.jac) * s2), 0, None))
    x = full(fit.x)
    lo_all, hi_all = full(lo), full(hi)
    lo95 = full(np.maximum(fit.x - 1.96 * se, lo))
    hi95 = full(np.minimum(fit.x + 1.96 * se, hi))
    return Params.from_vector(x), {"x": x, "lo95": lo95, "hi95": hi95, "lo": lo_all, "hi": hi_all,
                                   "cost": fit.cost, "n_obs": int(mask.sum()), "status": fit.status,
                                   "message": fit.message, "k_fixed": True}
