"""Diagnosis after the failed test: what the measured series stands for.

Run with  python -m pipeline.diagnosis_report  (after validation_report)
Writes publication/generated/diagnosis_wells.csv, diagnosis_totals.csv and
diagnosis_numbers.tex. Nothing here is fitted; it describes the measured wells.

Checks
1. Where the recharge zone's measured wells are: inside the ADWR model's active
   grid (the area the budget simulates) or not, and how far from the two large
   CAP facilities in Avra Valley (CAVSARP and SAVSARP).
2. How the zone's total rise over 2011 to 2024 depends on the statistic: the
   median of all wells (the calibration and test target), the median and the
   mean of wells inside the grid, and a declustered mean that first takes the
   median within each 2 mile block (4 by 4 model cells) and then averages the
   blocks, so that clusters of wells count once.
3. Depth to water near the two facilities, for the thickness of the dry layer
   recharge must cross.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import shape

from pipeline import adwr_model as am, budget as B, fetch, levels_report as lr
from pipeline import water_levels as wl
from pipeline.paths import GENERATED

CAP_AVRA = ("CAVSARP FULL SCALE USF", "SOUTHERN AVRA VALLEY STORAGE AND RECOVERY (SAVSRP)")
NEAR_MI = 3.0
BLOCK = 4
MI_BINS = [0, 2, 4, 8, 100]


def well_table():
    lv, _ = lr.build_series()
    locs = lv.groupby("site")[["lon", "lat"]].first()
    wy = wl.well_years(lv).merge(locs, left_on="site", right_index=True)
    ch = wl.well_changes(wl.well_years(lv)).merge(locs, left_on="site", right_index=True)
    d = fetch.adwr_tucson_model()
    m = am.load_model(d / "tuc2010" / "Input")
    active = (m.bas6.ibound.array > 0).any(axis=0)
    tr = pyproj.Transformer.from_crs("EPSG:4326", am.UTM_FT, always_xy=True)
    feats = json.loads(fetch.recharge_facilities().read_text())["features"]
    pts = [tr.transform(*shape(f["geometry"]).representative_point().coords[0])
           for f in feats if f["properties"]["NAME"] in CAP_AVRA]
    fx, fy = np.array(pts).T

    def place(df):
        x, y = tr.transform(df.lon.values, df.lat.values)
        c = ((x - am.X0_FT) // am.CELL_FT).astype(int)
        r = (am.NROW - 1 - ((y - am.Y0_FT) // am.CELL_FT)).astype(int)
        ok = (c >= 0) & (c < am.NCOL) & (r >= 0) & (r < am.NROW)
        grid = np.zeros(len(df), bool)
        grid[ok] = active[r[ok], c[ok]]
        mi = np.min(np.hypot(x[:, None] - fx[None], y[:, None] - fy[None]), axis=1) / 5280
        return df.assign(in_grid=grid, mi_to_cap=mi, block=(r // BLOCK) * 1000 + c // BLOCK,
                         row=r, col=c)

    return place(ch), place(wy)


def totals(ch, y0=2011, y1=2024):
    rows = []
    for z in B.ZONES:
        t = ch[(ch.zone == z) & ch.year.between(y0, y1)]
        g = t[t.in_grid]
        rows.append({
            "zone": z,
            "median_all_wells": t.groupby("year").rise_ft.median().sum(),
            "median_in_grid": g.groupby("year").rise_ft.median().sum(),
            "mean_in_grid": g.groupby("year").rise_ft.mean().sum(),
            "declustered_in_grid": g.groupby(["year", "block"]).rise_ft.median()
                                    .groupby("year").mean().sum()})
    return pd.DataFrame(rows)


def declustered_series(ch, start=1940, end=2024) -> pd.DataFrame:
    """Second revision's target: per zone and year, wells inside the simulated
    area only, median within each block, mean over blocks. Same columns as
    levels_by_zone.csv; a year is flagged with fewer than MIN_WELLS wells."""
    g = ch[ch.in_grid & ch.zone.isin(B.ZONES)]
    blk = g.groupby(["zone", "year", "block"]).rise_ft.median().groupby(["zone", "year"])
    stats = pd.DataFrame({"median_rise_ft": blk.mean(), "n_blocks": blk.size(),
                          "n_wells": g.groupby(["zone", "year"]).size()})
    idx = pd.MultiIndex.from_product([B.ZONES, range(start + 1, end + 1)], names=["zone", "year"])
    out = stats.reindex(idx).reset_index()
    out[["n_wells", "n_blocks"]] = out[["n_wells", "n_blocks"]].fillna(0).astype(int)
    out["flagged"] = out.n_wells < wl.MIN_WELLS
    return out


def numbers_tex(ch, wy, tot, val, tot_cal=None) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/diagnosis_report.py. Do not edit.\n"
    a = ch[ch.zone == "recharge"]
    for tag, (y0, y1) in (("Cal", (1985, 2010)), ("Test", (2011, 2024))):
        t = a[a.year.between(y0, y1)]
        out += macro(f"DiagWells{tag}", t.site.nunique())
        out += macro(f"DiagInGridPct{tag}", f"{100 * t.in_grid.mean():.0f}")
        out += macro(f"DiagNearPct{tag}", f"{100 * (t.mi_to_cap < NEAR_MI).mean():.0f}")
        out += macro(f"DiagFarPct{tag}", f"{100 * (t.mi_to_cap >= 8).mean():.0f}")
        b = t.groupby(pd.cut(t.mi_to_cap, MI_BINS), observed=True).rise_ft.median()
        out += macro(f"DiagRiseNear{tag}", f"{b.iloc[0]:+.1f}")
        out += macro(f"DiagRiseMid{tag}", f"{b.iloc[1]:+.1f}")
        out += macro(f"DiagRiseFar{tag}", f"{b.iloc[3]:+.1f}")
        og = t.groupby("in_grid").rise_ft.median()
        out += macro(f"DiagRiseOutGrid{tag}", f"{og.get(False, np.nan):+.1f}")
        out += macro(f"DiagRiseInGrid{tag}", f"{og.get(True, np.nan):+.1f}")
    tt = tot.set_index("zone")
    for z, tag in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
        out += macro(f"DiagMedAll{tag}", f"{tt.loc[z, 'median_all_wells']:+.0f}")
        out += macro(f"DiagMedGrid{tag}", f"{tt.loc[z, 'median_in_grid']:+.0f}")
        out += macro(f"DiagMeanGrid{tag}", f"{tt.loc[z, 'mean_in_grid']:+.0f}")
        out += macro(f"DiagDeclus{tag}", f"{tt.loc[z, 'declustered_in_grid']:+.0f}")
        out += macro(f"DiagBudget{tag}", f"{val.loc[z, 'budget_total_ft']:+.0f}")
    if tot_cal is not None:
        tc = tot_cal.set_index("zone")
        for z, tag in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
            out += macro(f"DiagCalMedAll{tag}", f"{tc.loc[z, 'median_all_wells']:+.0f}")
            out += macro(f"DiagCalDeclus{tag}", f"{tc.loc[z, 'declustered_in_grid']:+.0f}")
    for y in (2000, 2010, 2020):
        q = wy[(wy.year == y) & (wy.mi_to_cap < 2)]
        out += macro(f"DiagDtw{['TwoThousand', 'TwentyTen', 'TwentyTwenty'][(y - 2000) // 10]}",
                     f"{q.dtw_ft.median():.0f}")
    return out


def main():
    ch, wy = well_table()
    tot = totals(ch)
    tot_cal = totals(ch, 1985, 2010)
    val = pd.read_csv(GENERATED / "validation_direction.csv").set_index("zone")
    ch.to_csv(GENERATED / "diagnosis_wells.csv", index=False, float_format="%.3f")
    pd.concat([tot.assign(period="2011 to 2024"), tot_cal.assign(period="1985 to 2010")]).to_csv(
        GENERATED / "diagnosis_totals.csv", index=False, float_format="%.2f")
    (GENERATED / "diagnosis_numbers.tex").write_text(numbers_tex(ch, wy, tot, val, tot_cal))
    print(tot.round(1).to_string())
    print((GENERATED / "diagnosis_numbers.tex").read_text())


if __name__ == "__main__":
    main()
