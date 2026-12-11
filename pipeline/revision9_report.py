"""Ninth budget revision: the test years' pumping split among all three zones from AZ-Hydro's wells.

Run with  python -m pipeline.revision9_report  (after revision8_report).

RULE, fixed before the well data was read (2026-12-11).

Why. The eighth revision moved pumping between the recharge zone and the rest
using AZ-Hydro's subbasin shares, which cannot split the urban zone from the
river zone. Scored after the test, moving all recovery pumping out of the urban
and river zones helped Avra Valley and the river but made the urban zone rise
far too much, so the split between urban and river matters.

Data. AZ-Hydro's well package (Majumdar and others 2026, Zenodo
10.5281/zenodo.19057935, CC BY 4.0), Well_Package_m3.parquet: estimated
yearly groundwater pumping (Total_GW_m3, cubic meters) for every ADWR registry
well, trained on ADWR's well meter records 1984 to 2024. Wells are placed in
the zones by pipeline/zones.py. reduce_wells() sums them by zone and year,
1985 to 2024, into data/raw/v5/azhydro/zone_pumping.csv (needs pyarrow).

Precondition. Over 1985 to 2010 AZ-Hydro's yearly zone shares are set beside
the zone shares of pumping in ADWR's model (shares of the three zones'
total). AZ-Hydro is used only if both the recharge zone's share and the urban
zone's share of the urban and river zones correlate at 0.5 or more; otherwise
the result is reported and the eighth revision stays.

Change. As the eighth revision, but for all three zones. For each test year y
and zone z, with r_z(y) the zone's share of the three zones' pumping in the
seventh revision's inputs, a_z(y) AZ-Hydro's share and a_z0 its mean over
2006 to 2010, the zone pumps (r_z(y) + a_z(y) - a_z0) P(y), with negative
shares set to zero and the three renormalized to sum to one. Calibration is
unchanged (the seventh revision's parameters, asserted).

Adoption. The ninth replaces the eighth only if all hold. (1) The sum over
the three zones of the gap between the budget's and the measured total change
over 2011 to 2024 is smaller than the eighth's. (2) The urban yearly error is
no more than 10 percent above the eighth's. (3) Criteria two and four pass.

RESULT (2026-12-11): precondition fails (recharge r 0.72, urban of urban and river
r 0.22); not adopted, the eighth revision stays.

Writes publication/generated/revision9_numbers.tex and revision9_pumping.csv.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import budget as B, validation_report as vr, zones as Z  # noqa: E402
from pipeline import revision8_report as r8  # noqa: E402
from pipeline.paths import GENERATED, ROOT  # noqa: E402

CACHE = ROOT / "data/raw/v5/azhydro/zone_pumping.csv"
TOL = 1.10
TEST = r8.TEST
M3_PER_AF = 1233.48184


def reduce_wells(parquet: str) -> pd.DataFrame:
    """Sum AZ-Hydro's estimated well pumping by zone and year, 1985 to 2024."""
    import pyarrow.parquet as pq
    import shapely
    from pyproj import Transformer

    zs = Z.load()
    lo, la, hi, ha = shapely.union_all(list(zs.values())).bounds
    t = pq.read_table(parquet, columns=["REGISTRY_I", "Year", "geometry", "Total_GW_m3"],
                      filters=[("Year", ">=", 1985), ("Year", "<=", 2024)]).to_pandas()
    g = shapely.from_wkb(t.geometry.values)
    # the package is in NAD83 / UTM zone 12N
    x, y = Transformer.from_crs(26912, 4326, always_xy=True).transform(shapely.get_x(g), shapely.get_y(g))
    keep = (x >= lo) & (x <= hi) & (y >= la) & (y <= ha)
    t = t[keep].assign(lon=x[keep], lat=y[keep])
    t["zone"] = Z.assign(t.lon.values, t.lat.values, zs)
    t = t[t.zone != ""]
    out = (t.groupby(["Year", "zone"]).Total_GW_m3.sum() / M3_PER_AF).rename("af").reset_index()
    out.columns = ["year", "zone", "af"]
    out.to_csv(CACHE, index=False, float_format="%.1f")
    return out


def shares() -> pd.DataFrame:
    p = pd.read_csv(CACHE).pivot(index="year", columns="zone", values="af").reindex(columns=B.ZONES).fillna(0.0)
    return p.div(p.sum(axis=1), axis=0)


def moved_pumping(full: pd.DataFrame, a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a0 = a.loc[2006:2010].mean()
    out = full.copy()
    rows = []
    for y in range(TEST[0], TEST[1] + 1):
        m = (out.year == y) & (out.term == "pumping") & out.zone.isin(B.ZONES)
        p = out[m].set_index("zone").af.reindex(B.ZONES)
        tot = p.sum()
        r = p / tot
        new = (r + a.loc[y] - a0).clip(lower=0.0)
        new = new / new.sum()
        for z in B.ZONES:
            out.loc[m & (out.zone == z), "af"] = new[z] * tot
        rows.append({"year": y, **{f"{z}_before": r[z] for z in B.ZONES}, **{f"{z}_after": new[z] for z in B.ZONES}})
    return out, pd.DataFrame(rows)


def main() -> dict:
    a = shares()
    st = pd.read_csv(GENERATED / "stresses_1940_2010.csv").fillna({"zone": ""})
    pz = st[st.term.str.startswith("pumping_") & st.zone.isin(B.ZONES)].groupby(["year", "zone"]).af.sum().unstack()
    pz = pz.div(pz.sum(axis=1), axis=0).loc[1985:2010]
    ac = a.loc[1985:2010]
    corr_r = float(np.corrcoef(ac.recharge, pz.recharge)[0, 1])
    corr_u = float(np.corrcoef(ac.urban / (ac.urban + ac.river), pz.urban / (pz.urban + pz.river))[0, 1])
    usable = corr_r >= 0.5 and corr_u >= 0.5
    print("precondition: recharge r =", round(corr_r, 2), " urban of urban+river r =", round(corr_u, 2), usable)
    print(pd.concat({"azhydro": a.loc[2000:2024], "model": pz.loc[2000:2010]}, axis=1).round(3).to_string())

    x, lv7 = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    sy0 = b["sy"].set_index("zone").loc[B.ZONES, "median"].values
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, info7 = B.calibrate(s, lv7, sy0)
    want = json.loads((GENERATED / "budget_params_revised7.json").read_text())["fit"]["cost"]
    assert np.isclose(info7["cost"], want, rtol=1e-6)

    full8, _ = r8.moved_pumping(full, r8.avra_share())
    full9, moved = moved_pumping(full, a)
    R = {}
    for tag, f in (("8", full8), ("9", full9)):
        _, res = vr.score(dict(s=s, p=p7, levels=lv7), f, grav, levels=lv7)
        R[tag] = dict(res=res, c1=res["c1"].set_index("zone"), c2=res["c2"].set_index("zone"))
    n, e = R["9"], R["8"]
    obs = n["c2"]["observed_total_ft"]
    gap = lambda d: float(sum(abs(d["c2"].loc[z, "budget_total_ft"] - obs[z]) for z in B.ZONES))  # noqa: E731
    ok = dict(precondition=usable, gap=gap(n) < gap(e),
              urban=n["c1"].loc["urban", "rmse_budget"] <= TOL * e["c1"].loc["urban", "rmse_budget"],
              two_four=bool(n["res"]["ok2"] and n["res"]["ok4"]))
    adopt = all(ok.values())
    moved.to_csv(GENERATED / "revision9_pumping.csv", index=False, float_format="%.4f")

    def mac(k, v):
        return f"\\newcommand{{\\RevNine{k}}}{{{v}}}\n"

    o = "% Written by pipeline/revision9_report.py. Do not edit.\n"
    o += mac("CorrRecharge", f"{corr_r:.2f}") + mac("CorrUrban", f"{corr_u:.2f}")
    o += mac("Gap", f"{gap(n):.1f}") + mac("GapEight", f"{gap(e):.1f}")
    for z in B.ZONES:
        t = z.capitalize()
        o += mac(f"ShareBefore{t}", f"{100 * moved[f'{z}_before'].mean():.0f}")
        o += mac(f"ShareAfter{t}", f"{100 * moved[f'{z}_after'].mean():.0f}")
        o += mac(f"AzBase{t}", f"{100 * a.loc[2006:2010, z].mean():.0f}")
        o += mac(f"AzTest{t}", f"{100 * a.loc[TEST[0]:TEST[1], z].mean():.0f}")
        o += mac(f"TestSimTotal{t}", f"{n['c2'].loc[z, 'budget_total_ft']:+.1f}")
        o += mac(f"TestRmse{t}", f"{n['c1'].loc[z, 'rmse_budget']:.2f}")
        o += mac(f"Beats{t}", "beats" if n["c1"].loc[z, "beats"] else "does not beat")
    for i in range(1, 5):
        o += mac(f"Criterion{['One', 'Two', 'Three', 'Four'][i - 1]}", "PASS" if n["res"][f"ok{i}"] else "FAIL")
    o += mac("Grav", f"{n['res']['stat']:.1f}")
    o += mac("Adopted", "replaces" if adopt else "does not replace")
    (GENERATED / "revision9_numbers.tex").write_text(o)

    pd.set_option("display.width", 200)
    print(moved.round(3).to_string())
    for tag in ("8", "9"):
        print("revision", tag)
        print(R[tag]["c1"].round(2).to_string())
        print(R[tag]["c2"].round(2).to_string())
        print({k: R[tag]["res"][k] for k in ("ok1", "ok2", "ok3", "ok4", "stat")})
    print(ok, round(gap(n), 1), "vs", round(gap(e), 1), "adopt" if adopt else "not adopted")
    return dict(ok=ok, adopt=adopt)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        reduce_wells(sys.argv[1])
    main()
