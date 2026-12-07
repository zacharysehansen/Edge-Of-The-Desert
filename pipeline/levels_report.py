"""Ticket 01 outputs: zone water level series, coverage, figure and numbers.

Run with  python -m pipeline.levels_report
Writes publication/generated/levels_by_zone.csv, levels_numbers.tex and
publication/figures/levels_by_zone.pdf. Nothing in them is typed by hand.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pipeline import fetch, water_levels as wl, zones  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

# Reference categorical slots 1 to 3, one per zone, fixed order
COLORS = {"recharge": "#257de0", "urban": "#f47230", "river": "#00b894"}
LABELS = {"recharge": "Recharge zone (Avra Valley)", "urban": "Urban zone (central Tucson Basin)",
          "river": "River zone (Santa Cruz and Rillito)"}
TEXT, TEXT2 = "#191919", "#666666"
CAL0, CAL1, TEST1 = 1985, 2010, 2024


def build_series():
    zs = zones.load()
    lv = wl.combine(wl.load_gwsi(fetch.gwsi()), wl.load_usgs(fetch.usgs_levels()))
    lv = lv.assign(zone=zones.assign(lv.lon.values, lv.lat.values, zs))
    lv = lv[lv.zone != ""]
    series = wl.zone_series(wl.well_changes(wl.well_years(lv)), start=1940, end=TEST1)
    return lv, series


def figure(series, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    for ax in (a1, a2):
        ax.axvspan(CAL0, CAL1 + 0.5, color="#f2f2f2", lw=0)
        ax.axvspan(CAL1 + 0.5, TEST1 + 0.5, color="#e6e6e6", lw=0)
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    for z in zones.ZONES:
        s = series[series.zone == z]
        a1.plot(s.year, s.cumulative_rise_ft, color=COLORS[z], lw=2, label=LABELS[z])
        a1.annotate(z, (s.year.iloc[-1], s.cumulative_rise_ft.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
        a2.plot(s.year, s.n_wells, color=COLORS[z], lw=1.5)
    a2.axhline(wl.MIN_WELLS, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    a1.set_ylabel("Water level change since 1940 (ft)", color=TEXT, fontsize=9)
    a2.set_ylabel("Wells used", color=TEXT, fontsize=9)
    a1.text(CAL0 + 1, a1.get_ylim()[1], "calibration", va="top", fontsize=8, color=TEXT2)
    a1.text(CAL1 + 1.5, a1.get_ylim()[1], "test", va="top", fontsize=8, color=TEXT2)
    a1.legend(frameon=False, fontsize=8, loc="lower left")
    a2.set_xlim(1940, TEST1 + 6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def numbers_tex(lv, series) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/levels_report.py. Do not edit.\n"
    for z, tag in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
        out += macro(f"LevelRise{tag}TestYears", f"{wl.rise_between(series, z, CAL1, TEST1):.0f}")
        out += macro(f"LevelRise{tag}ToTwoThousandFive", f"{wl.rise_between(series, z, 1940, 2005):.0f}")
        s = series[(series.zone == z) & series.year.between(1941, TEST1)]
        out += macro(f"FlaggedYears{tag}", int(s.flagged.sum()))
    out += macro("WellsUsed", f"{lv[lv.year.between(1940, TEST1)].site.nunique():,}" if "year" in lv else
                 f"{lv[lv.date.dt.year.between(1940, TEST1)].site.nunique():,}")
    out += macro("LevelMeasurements", f"{len(lv[lv.date.dt.year.between(1940, TEST1)]):,}")
    out += macro("MinWells", wl.MIN_WELLS)
    return out


def main():
    GENERATED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    lv, series = build_series()
    series.to_csv(GENERATED / "levels_by_zone.csv", index=False, float_format="%.2f")
    (GENERATED / "levels_numbers.tex").write_text(numbers_tex(lv, series))
    figure(series, FIGURES / "levels_by_zone.pdf")
    print(open(GENERATED / "levels_numbers.tex").read())


if __name__ == "__main__":
    main()
