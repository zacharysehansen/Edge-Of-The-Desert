"""Where the urban zone falls short: near or far from the central well field.

Run with  python -m pipeline.urban_wells_report  (after revision4_report and
adwr_revision4_report). A diagnosis, not a test. Rules fixed before the run in
the publication (results, "Where the urban zone falls short", commit 1185600).

- Central well field: the smallest set of urban zone cells holding half of the
  zone's municipal and recovery pumping in ADWR's model over 1995 to 2000.
- Each measured urban well inside the active area is placed by distance to the
  nearest of those cells; wells with yearly changes in 2011 to 2024 are split
  into four bands of equal well count by that distance (locations only).
- Per band and year: median measured rise and median rise of ADWR's model
  without the double count over the same well years, summed over the test
  years. The fourth revision's zone rise is set beside them.
- Simulated head change 2010 to 2024 averaged over urban active cells per band.
- Reading: nearest band shortfall >= 2 x farthest band shortfall -> tied to the
  well field; all four shortfalls within a factor of two -> zone wide;
  otherwise mixed.

Writes publication/generated/urban_wells_bands.csv, urban_wells_series.csv,
urban_wells_numbers.tex and publication/figures/urban_wells.pdf.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import adwr_model as am, adwr_model_report as amr  # noqa: E402
from pipeline import adwr_revision4_report as a4, budget as B, fetch  # noqa: E402
from pipeline import diagnosis_report as dr, validation as V  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

FIELD_YEARS = (1995, 2000)
FIELD_SHARE = 0.5
TAGS = ["Near", "Mid", "Outer", "Far"]
TEXT, TEXT2, OBS, SIM, BUD = "#191919", "#666666", "#191919", "#2a9d6e", "#257de0"


def field_cells(zone) -> np.ndarray:
    """Mask of the smallest set of urban cells with half the 1995-2000 municipal
    and recovery pumping."""
    w = am.read_wells(fetch.adwr_tucson_model() / "tuc2010" / "Input" / "tuc2010q10.wel")
    w = w[w.year.between(*FIELD_YEARS) & w.tag.isin(["MU", "MR"]) & (w.af < 0)]
    w = w.assign(zone=zone[w.row, w.col])
    w = w[w.zone == "urban"]
    per = (-w.af).groupby([w.row, w.col]).sum().sort_values(ascending=False)
    k = int(np.searchsorted(per.cumsum().values, FIELD_SHARE * per.sum())) + 1
    mask = np.zeros(zone.shape, bool)
    for r, c in per.index[:k]:
        mask[r, c] = True
    return mask


def miles_to(mask: np.ndarray) -> np.ndarray:
    r, c = np.mgrid[0:am.NROW, 0:am.NCOL]
    pr, pc = np.where(mask)
    d = np.min(np.hypot(r[..., None] - pr, c[..., None] - pc), axis=-1)
    return d * am.CELL_FT / 5280


def main():
    src, m, zone, base, ti, _ = a4.setup()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "run"
        ws.mkdir()
        _, _, h, tw = a4._one((src, None, ws))
    ch, _ = dr.well_table()
    wc = amr.well_changes(tw, ch)
    field = field_cells(zone)
    mi = miles_to(field)
    w = wc[(wc.zone == "urban") & wc.year.between(B.CAL[0], V.TEST[1])].copy()
    w["mi"] = mi[w.row, w.col]
    test_sites = w[w.year.between(*V.TEST)].groupby("site").mi.first()
    edges = np.quantile(test_sites.values, [0, 0.25, 0.5, 0.75, 1.0])
    edges[0], edges[-1] = -1e-9, np.inf
    labels = [f"{a:.1f} to {b:.1f} mi" if np.isfinite(b) else f"{a:.1f} mi or more"
              for a, b in zip(np.maximum(edges[:-1], 0), edges[1:])]
    w["band"] = pd.cut(w.mi, edges, labels=labels, right=False)

    g = w.groupby(["band", "year"], observed=True)
    ser = pd.DataFrame({"observed_ft": g.rise_ft.median(), "simulated_ft": g.sim_ft.median(),
                        "n_wells": g.size()}).reset_index()
    bud = pd.read_csv(GENERATED / "revision4_levels.csv")
    bud = bud[(bud.zone == "urban")].set_index("year").budget_ft

    active = (m.bas6.ibound.array > 0).any(axis=0)
    uz = (zone == "urban") & active
    dh = tw[V.TEST[1]] - tw[2010]
    rows = []
    for lab, lo, hi in zip(labels, edges[:-1], edges[1:]):
        s = ser[(ser.band == lab) & ser.year.between(*V.TEST)]
        t = w[(w.band == lab) & w.year.between(*V.TEST)]
        cells = uz & (mi >= lo) & (mi < hi)
        rows.append({"band": lab, "wells": t.site.nunique(), "well_years": len(t),
                     "years": len(s), "observed_ft": s.observed_ft.sum(),
                     "adwr_ft": s.simulated_ft.sum(),
                     "budget_ft": bud.reindex(s.year).sum(),
                     "cells": int(cells.sum()),
                     "cell_mean_dh_2010_2024_ft": float(np.nanmean(dh[cells]))})
    bands = pd.DataFrame(rows)
    bands["adwr_shortfall_ft"] = bands.observed_ft - bands.adwr_ft
    bands["budget_shortfall_ft"] = bands.observed_ft - bands.budget_ft
    sf = bands.adwr_shortfall_ft.values
    if sf[0] >= 2 * sf[-1] and sf[0] > 0:
        reading = "tied to the well field"
    elif sf.min() > 0 and sf.max() <= 2 * sf.min():
        reading = "zone wide"
    else:
        reading = "mixed"

    # share of measured test well years by band, and the zone's area by band
    share_cells = bands.cells / bands.cells.sum()
    tot = pd.read_csv(GENERATED / "diagnosis_totals.csv")
    tot = tot[(tot.zone == "urban") & (tot.period == "2011 to 2024")].iloc[0]

    bands.to_csv(GENERATED / "urban_wells_bands.csv", index=False, float_format="%.2f")
    ser.to_csv(GENERATED / "urban_wells_series.csv", index=False, float_format="%.3f")

    def mac(n, v):
        return f"\\newcommand{{\\UrbWell{n}}}{{{v}}}\n"

    out = "% Written by pipeline/urban_wells_report.py. Do not edit.\n"
    out += mac("FieldCells", int(field.sum()))
    out += mac("Reading", reading)
    out += mac("Wells", int(test_sites.size))
    out += mac("MedianAll", f"{tot.median_in_grid:+.1f}")
    out += mac("Declustered", f"{tot.declustered_in_grid:+.1f}")
    # added after the run, outside the fixed reading: bands weighted by area
    out += mac("AreaWeighted", f"{(bands.observed_ft * share_cells).sum():+.1f}")
    out += mac("AreaWeightedAdwr", f"{(bands.adwr_ft * share_cells).sum():+.1f}")
    out += mac("NearTwoPct", f"{100 * (bands.wells.iloc[:3].sum() / bands.wells.sum()):.0f}")
    out += mac("NearTwoAreaPct", f"{100 * share_cells.iloc[:3].sum():.0f}")
    out += mac("BudgetTotal", f"{bud.reindex(range(V.TEST[0], V.TEST[1] + 1)).sum():+.1f}")
    for tag, (_, b), sh in zip(TAGS, bands.iterrows(), share_cells):
        out += mac(f"{tag}Band", b.band)
        out += mac(f"{tag}Wells", int(b.wells))
        out += mac(f"{tag}Obs", f"{b.observed_ft:+.1f}")
        out += mac(f"{tag}Adwr", f"{b.adwr_ft:+.1f}")
        out += mac(f"{tag}Budget", f"{b.budget_ft:+.1f}")
        out += mac(f"{tag}Short", f"{b.adwr_shortfall_ft:+.1f}")
        out += mac(f"{tag}Cell", f"{b.cell_mean_dh_2010_2024_ft:+.1f}")
        out += mac(f"{tag}AreaPct", f"{100 * sh:.0f}")
    (GENERATED / "urban_wells_numbers.tex").write_text(out)
    figure(ser, bands, FIGURES / "urban_wells.pdf")
    pd.set_option("display.width", 220)
    print(bands.round(2).to_string())
    print(out)


def figure(ser, bands, path):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
    for ax, (_, b) in zip(axes, bands.iterrows()):
        t = ser[ser.band == b.band].set_index("year").reindex(range(B.CAL[0], V.TEST[1] + 1))
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        ax.plot(t.index, t.observed_ft.fillna(0).cumsum(), color=OBS, lw=2,
                label="Measured (median of wells in the band)")
        ax.plot(t.index, t.simulated_ft.fillna(0).cumsum(), color=SIM, lw=2, ls=(0, (4, 2)),
                label="ADWR model without the double count, same wells")
        ax.set_title(f"{b.band} ({int(b.wells)} wells)", fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("Water level change since 1984 (ft)", color=TEXT, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
