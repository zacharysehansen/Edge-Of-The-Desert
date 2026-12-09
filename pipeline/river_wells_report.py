"""Where the river zone's measured wells are: by reach.

Run with  python -m pipeline.river_wells_report  (after adwr_revision4_report
and revision5_report). A diagnosis, not a test. Rules fixed before the run in
the publication (results, "Where the river wells are", commit 6463ed8).

- River wells inside the active area go to a reach by the nearer channel and
  latitude: Rillito, Santa Cruz above the Roger Road outfall
  (adwr_model.EFFLUENT_REACH_LAT) and below it. Active river cells are placed
  the same way to give each reach's weight.
- Yearly river change weighted by area = reach medians x weights; a reach with
  fewer than MIN_REACH_WELLS wells that year is left out and the other weights
  scaled up.
- Per reach: median measured and median ADWR model (without the double count)
  change over the same well years, summed over 1985-2010 and 2011-2024.
- Reading: weighted total differs from the median well total by more than a
  third of the median well total in either period -> the target depends on
  where wells were measured; otherwise the miss lies in the budget or inputs.

Writes publication/generated/river_wells_reaches.csv, levels_river_area_weighted.csv,
river_wells_numbers.tex and publication/figures/river_wells.pdf.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shapely.geometry import Point, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from pipeline import adwr_model as am, adwr_model_report as amr  # noqa: E402
from pipeline import adwr_revision4_report as a4, budget as B  # noqa: E402
from pipeline import diagnosis_report as dr, fetch, validation as V  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

MIN_REACH_WELLS = 3
SHARE = 1 / 3
REACHES = ("rillito", "above", "below")
LABELS = {"rillito": "Rillito", "above": "Santa Cruz above Roger Road",
          "below": "Santa Cruz below Roger Road"}
TEXT, TEXT2, OBS, SIM = "#191919", "#666666", "#191919", "#2a9d6e"


def channels():
    d = json.loads((fetch.RAW / "nhd_santacruz_rillito.geojson").read_text())
    return {n: unary_union([shape(f["geometry"]) for f in d["features"]
                            if f["properties"]["gnis_name"] == n])
            for n in ("Santa Cruz River", "Rillito River")}


def reach_of(lon, lat, ch) -> np.ndarray:
    pts = [Point(x, y) for x, y in zip(lon, lat)]
    dsc = np.array([ch["Santa Cruz River"].distance(p) for p in pts])
    dri = np.array([ch["Rillito River"].distance(p) for p in pts])
    return np.where(dri < dsc, "rillito",
                    np.where(np.asarray(lat) > am.EFFLUENT_REACH_LAT, "below", "above"))


def weighted(w: pd.DataFrame, share: pd.Series, col: str) -> pd.Series:
    g = w.groupby(["year", "reach"])[col].agg(["median", "size"]).unstack("reach")
    med = g["median"].reindex(columns=REACHES)
    n = g["size"].reindex(columns=REACHES).fillna(0)
    wt = pd.DataFrame(np.where(n >= MIN_REACH_WELLS, share.loc[list(REACHES)].values, 0.0),
                      index=g.index, columns=REACHES)
    wt = wt.div(wt.sum(axis=1), axis=0)
    return (med.fillna(0) * wt).sum(axis=1).where(wt.sum(axis=1) > 0)


def main():
    src, m, zone, base, ti, _ = a4.setup()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "run"
        ws.mkdir()
        _, _, _, tw = a4._one((src, None, ws))
    ch_ = channels()
    wells, _ = dr.well_table()
    wc = amr.well_changes(tw, wells)
    w = wc[wc.in_grid & (wc.zone == "river") & wc.year.between(B.CAL[0], V.TEST[1])].copy()
    w["reach"] = reach_of(w.lon.values, w.lat.values, ch_)

    lon, lat = am.cell_lonlat()
    active = (m.bas6.ibound.array > 0).any(axis=0)
    rc = (zone == "river") & active
    cr = reach_of(lon[rc], lat[rc], ch_)
    share = pd.Series(cr).value_counts(normalize=True)

    obs_w = weighted(w, share, "rise_ft")
    sim_w = weighted(w, share, "sim_ft")
    lv = pd.read_csv(GENERATED / "levels_by_zone.csv")
    med = lv[(lv.zone == "river") & ~lv.flagged].set_index("year").median_rise_ft
    r5 = pd.read_csv(GENERATED / "revision5_levels.csv")
    r5 = r5[r5.zone == "river"].set_index("year").budget_ft

    rows, periods = [], {"cal": B.CAL, "test": V.TEST}
    for r in REACHES:
        rec = {"reach": r, "share_cells": share.get(r, 0.0)}
        for tag, (y0, y1) in periods.items():
            t = w[(w.reach == r) & w.year.between(y0, y1)]
            g = t.groupby("year")
            ok = g.size() >= MIN_REACH_WELLS
            rec[f"{tag}_wells"] = t.site.nunique()
            rec[f"{tag}_years"] = int(ok.sum())
            rec[f"{tag}_observed_ft"] = g.rise_ft.median()[ok].sum()
            rec[f"{tag}_adwr_ft"] = g.sim_ft.median()[ok].sum()
        rows.append(rec)
    reaches = pd.DataFrame(rows)
    tot = {}
    for tag, (y0, y1) in periods.items():
        yrs = range(y0, y1 + 1)
        tot[tag] = dict(median=med.reindex(yrs).sum(), area=obs_w.reindex(yrs).sum(),
                        adwr_area=sim_w.reindex(yrs).sum(), budget=r5.reindex(yrs).sum())
    depends = any(abs(tot[t]["area"] - tot[t]["median"]) > SHARE * abs(tot[t]["median"])
                  for t in periods)
    comp = w.groupby(["year", "reach"]).size().unstack(fill_value=0).reindex(columns=REACHES)
    comp = comp.div(comp.sum(axis=1), axis=0)

    reaches.to_csv(GENERATED / "river_wells_reaches.csv", index=False, float_format="%.2f")
    pd.DataFrame({"zone": "river", "year": obs_w.index, "median_rise_ft": obs_w.values,
                  "adwr_ft": sim_w.reindex(obs_w.index).values,
                  "flagged": obs_w.isna().values}).to_csv(
        GENERATED / "levels_river_area_weighted.csv", index=False, float_format="%.3f")

    def mac(n, v):
        return f"\\newcommand{{\\RivWell{n}}}{{{v}}}\n"

    tags = {"rillito": "Rillito", "above": "Above", "below": "Below"}
    o = "% Written by pipeline/river_wells_report.py. Do not edit.\n"
    o += mac("Reading", "depends on where wells were measured" if depends else
             "does not depend on where wells were measured")
    for _, b in reaches.iterrows():
        t = tags[b.reach]
        o += mac(f"{t}Share", f"{100 * b.share_cells:.0f}")
        for p in periods:
            pt = "Cal" if p == "cal" else "Test"
            o += mac(f"{t}{pt}Obs", f"{b[f'{p}_observed_ft']:+.1f}")
            o += mac(f"{t}{pt}Adwr", f"{b[f'{p}_adwr_ft']:+.1f}")
            o += mac(f"{t}{pt}Wells", int(b[f"{p}_wells"]))
            o += mac(f"{t}{pt}Years", int(b[f"{p}_years"]))
        o += mac(f"{t}CompMin", f"{100 * comp[b.reach].loc[B.CAL[0]:V.TEST[1]].min():.0f}")
        o += mac(f"{t}CompMax", f"{100 * comp[b.reach].loc[B.CAL[0]:V.TEST[1]].max():.0f}")
    for p, d in tot.items():
        pt = "Cal" if p == "cal" else "Test"
        o += mac(f"{pt}Median", f"{d['median']:+.1f}")
        o += mac(f"{pt}Area", f"{d['area']:+.1f}")
        o += mac(f"{pt}AdwrArea", f"{d['adwr_area']:+.1f}")
        o += mac(f"{pt}Budget", f"{d['budget']:+.1f}")
    (GENERATED / "river_wells_numbers.tex").write_text(o)
    figure(w, med, obs_w, FIGURES / "river_wells.pdf")
    pd.set_option("display.width", 220)
    print(share)
    print(reaches.round(2).to_string())
    print(tot, depends)
    print(comp.round(2).loc[B.CAL[0]:].to_string())
    print(o)


def figure(w, med, obs_w, path):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
    yrs = range(B.CAL[0], V.TEST[1] + 1)
    for ax, r in zip(axes[:3], REACHES):
        t = w[w.reach == r].groupby("year")
        ok = t.size() >= MIN_REACH_WELLS
        o = t.rise_ft.median().where(ok).reindex(yrs)
        s = t.sim_ft.median().where(ok).reindex(yrs)
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        ax.plot(yrs, o.fillna(0).cumsum(), color=OBS, lw=2, label="Measured (median of wells)")
        ax.plot(yrs, s.fillna(0).cumsum(), color=SIM, lw=2, ls=(0, (4, 2)),
                label="ADWR model without the double count, same wells")
        ax.set_title(LABELS[r], fontsize=9, color=TEXT, loc="left")
    ax = axes[3]
    ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
    ax.plot(yrs, med.reindex(yrs).fillna(0).cumsum(), color="#9a9a9a", lw=1.5, label="Median well, whole zone")
    ax.plot(yrs, obs_w.reindex(yrs).fillna(0).cumsum(), color=OBS, lw=2, ls=(0, (1, 1)),
            label="Reaches weighted by area")
    ax.set_title("Whole river zone", fontsize=9, color=TEXT, loc="left")
    for ax in axes:
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("Water level change since 1984 (ft)", color=TEXT, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    h2, lab2 = axes[3].get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
