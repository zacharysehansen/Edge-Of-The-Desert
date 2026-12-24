"""Eleventh revision: farm and town pumping placed by zone from AZ-Hydro's 2 km rasters.

Run with  python -m pipeline.revision11_report  (after azhydro_zones).

RULE, fixed before the run (2026-12-21).

Why. The stand in (two zone budget on the tenth revision's inputs) still rises
too far in Avra Valley over 2011 to 2024 (criterion one fails there). Since the
tenth revision, Tucson Water's Clearwater recovery in Avra Valley is ADWR's
record, but every other sector's test year pumping is still ADWR's yearly AMA
total split among the zones by that sector's 2006 to 2010 shares in ADWR's
model. Pumping by well was requested from ADWR on 2026-12-07 and is not
expected (user, 2026-12-21). The eighth revision moved pumping by AZ-Hydro's
subbasin shares, but the Avra Valley subbasin is not the recharge zone, and the
tenth revision dropped that move.

Data. AZ-Hydro (Majumdar and others 2026, Zenodo 10.5281/zenodo.19057935,
CC BY 4.0), per year rasters of groundwater pumping in acre feet on a 2 km grid,
Total_GW and Irrigation_GW (band 1, the estimate), 1984 to 2024, from the
headline archive (pipeline/azhydro_zones.py reads them into
data/raw/v5/azhydro/zone_shares.csv). A cell belongs to the zone its center
falls in (pipeline/zones.geojson). Non irrigation pumping is Total_GW less
Irrigation_GW. Before this rule was written no raster had been read and no
water levels were run.

Change. For each test year y and each sector group k, agriculture (Irrigation
rasters) and town pumping other than recovery, meaning municipal and
industrial other (non irrigation rasters): with P_k(y) the sector's pumping in
the three zones in the stresses (pipeline/test_years_report), r_k(y) the
recharge zone's share of it, a_k(y) AZ-Hydro's recharge zone share of the
group's pumping in the three zones and a0_k its mean over 2006 to 2010, the
recharge zone pumps max(0, min(1, r_k(y) + a_k(y) - a0_k)) P_k(y) of the
sector and the urban and river zones share the rest in their present ratio for
that sector and year. Recovery pumping (the tenth revision's records), mining,
pumping outside the zones and every recharge term are unchanged. The
calibration years are unchanged, so the parameters are the two zone budget's
(asserted).

Adoption. The eleventh revision replaces the tenth's inputs under the two zone
stand in only if all of these hold, scored as pipeline/two_zone_check scores
it. (1) Criteria two and four pass. (2) Avra Valley's yearly root mean square
error over the test years is lower than the tenth's. (3) The city's is no more
than 10 percent above the tenth's. Criterion one and the gravity statistic are
reported, not required. If adopted, the engine's 2020 to 2024 base terms are
rebuilt from these inputs (engine_data_report), and the ensemble is rerun.

DROPPED (user, 2026-12-21). RESULT (2026-12-21), PROVISIONAL AND ON HOLD: scored as adopted by the rule, but the
data check afterwards found two problems (empty cells inside the zones, and a
two to three fold step in non irrigation pumping in all zones over 2022 to 2024),
so nothing is adopted until they are explained. Provisional scores: Avra Valley yearly RMSE 1.356 -> 1.290 ft, city
0.758 -> 0.794 (+4.8%), criteria two and four pass, criterion one still fails
in both zones. Avra Valley over 2011 to 2024: +27.1 ft (tenth +28.1, measured
+10.0); city +11.4 (tenth +10.7, measured +7.3). AZ-Hydro moves 0 to 3,100
acre feet a year of farm pumping and -2,100 to +2,000 of town pumping into
Avra Valley, too little to close a gap of roughly 48,000 acre feet a year.
The engine and budget2.fit() stay on the tenth revision's inputs.

Writes publication/generated/revision11_scores.csv and revision11_pumping.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import budget as B, budget2 as b2, two_zone_check as tz, validation as V
from pipeline import revision8_report as r8, revision10_report as r10
from pipeline.paths import GENERATED, ROOT

SHARES = ROOT / "data/raw/v5/azhydro/zone_shares.csv"
GROUPS = {"Irrigation_GW": ["pumping_agriculture"],
          "Non_Irrigation_GW": ["pumping_municipal", "pumping_industrial_other"]}
TEST = V.TEST


def azhydro_share() -> pd.DataFrame:
    """AZ-Hydro's recharge zone share of each group's pumping in the three zones, by year."""
    z = pd.read_csv(SHARES)
    out = {}
    for g in GROUPS:
        t = z.pivot(index="year", columns="zone", values=g)
        out[g] = t["recharge"] / t[list(B.ZONES)].sum(axis=1)
    return pd.DataFrame(out)


def moved(full: pd.DataFrame, share: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = pd.read_csv(GENERATED / "stresses_2011_2024.csv", keep_default_na=False)
    st = st[st.zone.isin(B.ZONES)]
    out = full.copy()
    out["af"] = out.af.astype(float)
    rows = []
    for y in range(TEST[0], TEST[1] + 1):
        pmp = (out.year == y) & (out.term == "pumping")
        for g, terms in GROUPS.items():
            p = st[(st.year == y) & st.term.isin(terms)].groupby("zone").af.sum().reindex(B.ZONES).fillna(0.0)
            tot = p.sum()
            r = p["recharge"] / tot
            a0 = share.loc[2006:2010, g].mean()
            r_new = min(1.0, max(0.0, r + share.loc[y, g] - a0))
            d = (r_new - r) * tot  # moved into the recharge zone
            ur = p[["urban", "river"]]
            out.loc[pmp & (out.zone == "recharge"), "af"] += d
            for zz in ("urban", "river"):
                out.loc[pmp & (out.zone == zz), "af"] -= d * ur[zz] / ur.sum()
            rows.append({"year": y, "group": g, "sector_af": tot, "share_before": r, "share_after": r_new,
                         "azhydro_share": share.loc[y, g], "azhydro_2006_2010": a0, "moved_af": d})
    assert (out[out.term == "pumping"].af >= -1e-6).all(), "negative pumping"
    return out, pd.DataFrame(rows)


def score(f2fit: dict, full3: pd.DataFrame) -> dict:
    """The two zone budget, parameters fixed, on one set of three zone inputs, scored as two_zone_check."""
    s = f2fit["setup"]
    years, area, p, w = s["years"], s["area"], f2fit["p"], s["weights"]
    f2 = tz.merge_inputs(full3)
    nm = tz.net(f2, years)
    cal = (years >= B.CAL[0]) & (years <= B.CAL[1])
    assert np.allclose(nm[cal], f2fit["net2"][cal]), "calibration inputs must not change"
    sim = tz.obs_eq(w, tz.run(area, p, nm, years)["dH"])
    obs = s["obs"]
    out = {}
    test = (years >= TEST[0]) & (years <= TEST[1])
    for j, z in enumerate(b2.ZONES):
        o, m = obs[:, j], sim[:, j]
        ok = test & ~np.isnan(o) & ~np.isnan(np.r_[np.nan, o[:-1]])
        e = float(np.sqrt(np.mean((o[ok] - m[ok]) ** 2)))
        pe = float(np.sqrt(np.mean((o[ok] - np.r_[np.nan, o[:-1]][ok]) ** 2)))
        t = test & ~np.isnan(o)
        out[z] = {"rmse": e, "persistence": pe, "beats": e < pe, "obs_total": float(o[t].sum()),
                  "sim_total": float(m[t].sum()), "same_sign": bool(np.sign(o[t].sum()) == np.sign(m[t].sum()))}
    base = np.cumsum(tz.run(area, p, nm, years)["dH"], axis=0)[-1]
    lev = []
    for j, z in enumerate(b2.ZONES):
        for kind, up in (("pumping", -1), ("recharge", 1)):
            for fct in (1.1, 0.9):
                dd = np.cumsum(tz.run(area, p, tz.net(f2, years, {(z, kind): fct}), years)["dH"], axis=0)[-1] - base
                want = up * (1 if fct > 1 else -1)
                lev.append(bool(np.sign(dd[j]) == want and dd[1 - j] * want >= -1e-9))
    out["c2"] = all(out[z]["same_sign"] for z in b2.ZONES)
    out["c4"] = sum(lev) == len(lev)
    out["c1"] = all(out[z]["beats"] for z in b2.ZONES)
    return out


def main() -> dict:
    f = b2.fit()
    full10 = f["inputs10"]
    share = azhydro_share()
    full11, table = moved(full10, share)
    r10, r11 = score(f, full10), score(f, full11)
    adopt = bool(r11["c2"] and r11["c4"] and r11["recharge"]["rmse"] < r10["recharge"]["rmse"]
                 and r11["city"]["rmse"] <= 1.10 * r10["city"]["rmse"])
    rows = []
    for tag, r in (("tenth", r10), ("eleventh", r11)):
        for z in b2.ZONES:
            rows.append({"inputs": tag, "zone": z, **r[z], "c1": r["c1"], "c2": r["c2"], "c4": r["c4"]})
    pd.DataFrame(rows).to_csv(GENERATED / "revision11_scores.csv", index=False, float_format="%.3f")
    table.to_csv(GENERATED / "revision11_pumping.csv", index=False, float_format="%.3f")
    print(share.loc[2000:2024].round(3).to_string())
    print(table.round(3).to_string())
    print(pd.DataFrame(rows).round(2).to_string())
    print("MEETS THE ADOPTION RULE (on hold: data check, see RESULT)" if adopt else "NOT ADOPTED")
    return {"adopt": adopt, "r10": r10, "r11": r11, "inputs": full11}


if __name__ == "__main__":
    main()
