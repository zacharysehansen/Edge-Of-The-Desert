"""Where ADWR's model overshoots in Avra Valley: near or far from the CAP facilities.

Run with  python -m pipeline.nearfar_report  (after adwr_model_report and
diagnosis_report). A diagnosis, not a test. Rules fixed before the run in the
publication (results, "Where ADWR's model overshoots in Avra Valley").

- One run of ADWR's model on the 2011 to 2024 test inputs, as in adwr_model_report.
- Recharge zone well years inside the active area are grouped by distance to
  the nearer of CAVSARP and SAVSARP (0-2, 2-4, 4-8, 8+ miles). Per band and year,
  median measured and median simulated rise over the same well years, summed
  over 1985-2010 and 2011-2024.
- Simulated head change 2010 to 2024 averaged over the recharge zone's active
  cells in each band.
- A band is reported only with at least MIN_WELLS wells in the test years.

Writes publication/generated/nearfar_bands.csv, nearfar_series.csv,
nearfar_numbers.tex and publication/figures/nearfar.pdf.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyproj  # noqa: E402

from pipeline import adwr_model as am, adwr_model_report as amr, budget as B  # noqa: E402
from pipeline import diagnosis_report as dr, validation as V  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

MIN_WELLS = 10
BANDS = [0, 2, 4, 8, 100]
BAND_LABELS = ["0 to 2 mi", "2 to 4 mi", "4 to 8 mi", "8 mi or more"]
BAND_TAGS = ["Near", "Mid", "Outer", "Far"]
TEXT, TEXT2, OBS, SIM = "#191919", "#666666", "#191919", "#7a4fc9"


def facility_xy() -> np.ndarray:
    """CAVSARP and SAVSARP points, placed as in diagnosis_report."""
    import json

    from shapely.geometry import shape

    from pipeline import fetch

    tr = pyproj.Transformer.from_crs("EPSG:4326", am.UTM_FT, always_xy=True)
    feats = json.loads(fetch.recharge_facilities().read_text())["features"]
    return np.array([tr.transform(*shape(f["geometry"]).representative_point().coords[0])
                     for f in feats if f["properties"]["NAME"] in dr.CAP_AVRA])


def cell_miles(fxy: np.ndarray) -> np.ndarray:
    r, c = np.mgrid[0:am.NROW, 0:am.NCOL]
    x = am.X0_FT + (c + 0.5) * am.CELL_FT
    y = am.Y0_FT + (am.NROW - 1 - r + 0.5) * am.CELL_FT
    d = np.min([np.hypot(x - fx, y - fy) for fx, fy in fxy], axis=0)
    return d / 5280


def band_of(mi) -> pd.Categorical:
    return pd.cut(mi, BANDS, labels=BAND_LABELS, right=False)


def main():
    src, m, zone, base, ti = amr.setup()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "run"
        ws.mkdir()
        _, notes, h, tw = amr._one((src, ti, None, ws))
    ch, _ = dr.well_table()
    wc = amr.well_changes(tw, ch)
    w = wc[(wc.zone == "recharge") & wc.year.between(B.CAL[0], V.TEST[1])].copy()
    w["band"] = band_of(w.mi_to_cap)

    g = w.groupby(["band", "year"], observed=True)
    ser = pd.DataFrame({"observed_ft": g.rise_ft.median(), "simulated_ft": g.sim_ft.median(),
                        "n_wells": g.size()}).reset_index()

    fxy = facility_xy()
    mi = cell_miles(fxy)
    active = (m.bas6.ibound.array > 0).any(axis=0)
    rz = (zone == "recharge") & active
    dh = tw[V.TEST[1]] - tw[2010]
    rows = []
    for (lo, hi), lab in zip(zip(BANDS[:-1], BANDS[1:]), BAND_LABELS):
        cells = rz & (mi >= lo) & (mi < hi)
        rec = {"band": lab, "cells": int(cells.sum()),
               "cell_mean_dh_2010_2024_ft": float(np.nanmean(dh[cells])) if cells.any() else np.nan}
        for tag, (y0, y1) in (("cal", B.CAL), ("test", V.TEST)):
            s = ser[(ser.band == lab) & ser.year.between(y0, y1)]
            t = w[(w.band == lab) & w.year.between(y0, y1)]
            rec[f"{tag}_wells"] = t.site.nunique()
            rec[f"{tag}_well_years"] = len(t)
            rec[f"{tag}_observed_ft"] = s.observed_ft.sum()
            rec[f"{tag}_simulated_ft"] = s.simulated_ft.sum()
        rec["test_excess_ft"] = rec["test_simulated_ft"] - rec["test_observed_ft"]
        rec["reported"] = rec["test_wells"] >= MIN_WELLS
        rows.append(rec)
    bands = pd.DataFrame(rows)
    allw = w[w.year.between(*V.TEST)]
    total_excess = (allw.groupby("year").sim_ft.median().sum()
                    - allw.groupby("year").rise_ft.median().sum())

    bands.to_csv(GENERATED / "nearfar_bands.csv", index=False, float_format="%.2f")
    ser.to_csv(GENERATED / "nearfar_series.csv", index=False, float_format="%.3f")
    (GENERATED / "nearfar_numbers.tex").write_text(numbers_tex(bands, total_excess))
    figure(ser, bands, FIGURES / "nearfar.pdf")
    pd.set_option("display.width", 220)
    print(bands.round(2).to_string())
    print((GENERATED / "nearfar_numbers.tex").read_text())


def numbers_tex(bands, total_excess) -> str:
    def mac(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/nearfar_report.py. Do not edit.\n"
    out += mac("NearFarMinWells", MIN_WELLS)
    out += mac("NearFarTotalExcess", f"{total_excess:+.0f}")
    for tag, (_, b) in zip(BAND_TAGS, bands.iterrows()):
        p = f"NearFar{tag}"
        out += mac(f"{p}Wells", int(b.test_wells))
        out += mac(f"{p}WellYears", int(b.test_well_years))
        out += mac(f"{p}Reported", "yes" if b.reported else "no")
        for k, col in (("Obs", "test_observed_ft"), ("Sim", "test_simulated_ft"),
                       ("CalObs", "cal_observed_ft"), ("CalSim", "cal_simulated_ft"),
                       ("Excess", "test_excess_ft"), ("Cell", "cell_mean_dh_2010_2024_ft")):
            out += mac(f"{p}{k}", f"{b[col]:+.0f}")
        out += mac(f"{p}Cells", int(b.cells))
        out += mac(f"{p}SinceObs", f"{b.cal_observed_ft + b.test_observed_ft:+.0f}")
        out += mac(f"{p}SinceSim", f"{b.cal_simulated_ft + b.test_simulated_ft:+.0f}")
    return out


def figure(ser, bands, path):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
    for ax, lab in zip(axes, BAND_LABELS):
        t = ser[ser.band == lab].set_index("year").reindex(range(B.CAL[0], V.TEST[1] + 1))
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        ax.plot(t.index, t.observed_ft.fillna(0).cumsum(), color=OBS, lw=2,
                label="Measured (median of wells in the band)")
        ax.plot(t.index, t.simulated_ft.fillna(0).cumsum(), color=SIM, lw=2, ls=(0, (4, 2)),
                label="ADWR model at the same wells")
        n = int(bands.set_index("band").loc[lab, "test_wells"])
        ax.set_title(f"{lab} ({n} wells in 2011 to 2024)", fontsize=9, color=TEXT, loc="left")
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
