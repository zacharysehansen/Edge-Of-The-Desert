"""Ticket 05 outputs: gravity storage change per zone and interval.

Run with  python -m pipeline.gravity_report  (after pipeline.levels_report)
Writes into publication/generated: gravity_stations.csv, gravity_zone_intervals.csv,
gravity_report_basins.csv and gravity_numbers.tex, and
publication/figures/gravity_by_zone.pdf.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import fetch, gravity as g, zones  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
COLORS = {"recharge": "#257de0", "urban": "#f47230", "river": "#00b894"}
LABELS = {"recharge": "Recharge zone", "urban": "Urban zone", "river": "River zone"}
SY_POOL_ANDERSON = 0.27  # mean of 10 well sites, Pool and Anderson (2008, SIR 2007-5275) abstract


def build():
    d = fetch.usgs_gravity()
    st = pd.concat([g.tucson_2016_2019(d / "g2016_2019.csv"),
                    g.tucson_2019_2021(d / "g2016_2019.csv", d / "g2021.csv"),
                    g.river_network(d / "heritage_2019_2024.csv")], ignore_index=True)
    st = g.assign_zones(st).dropna(subset=["dh2o_ft"])
    summ = g.zone_summary(st)
    basins = g.report_table1(d / "sir2018.txt")
    levels = pd.read_csv(GENERATED / "levels_by_zone.csv")
    return st, summ, basins, levels


def implied_sy(summ, levels) -> pd.DataFrame:
    """Gravity storage change over the zone's median water level rise, same years."""
    rows = []
    for _, r in summ[summ.network == "tucson"].iterrows():
        lv = levels[(levels.zone == r.zone) & (levels.year > r.start) & (levels.year <= r.end)]
        rise = lv.median_rise_ft.where(~lv.flagged).sum()
        rows.append({**r.to_dict(), "level_rise_ft": rise,
                     "implied_sy": r.mean_ft / rise if abs(rise) >= 1 else np.nan})
    return pd.DataFrame(rows)


def numbers_tex(st, summ, basins, isy) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/gravity_report.py. Do not edit.\n"
    t = st[st.network == "tucson"]
    out += macro("GravityStationsTucson", t.station.nunique())
    out += macro("GravityStationsOutside", t[t.zone == ""].station.nunique())
    out += macro("GravityStationsRiverNetwork", st[st.network == "river"].station.nunique())
    s = summ.set_index(["network", "start", "end", "zone"])
    for (a, b), tag in (((2016, 2018), "SixteenEighteen"), ((2018, 2019), "EighteenNineteen"),
                        ((2019, 2021), "NineteenTwentyOne")):
        for z, zt in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
            r = s.loc[("tucson", a, b, z)]
            out += macro(f"Grav{zt}{tag}", f"{r.mean_ft:+.1f}")
            out += macro(f"Grav{zt}{tag}Se", f"{r.se_ft:.1f}")
            out += macro(f"Grav{zt}{tag}N", int(r.n))
    rv = summ[(summ.network == "river") & (summ.zone == "river")]
    out += macro("GravRiverYearlyMin", f"{rv.mean_ft.min():+.1f}")
    out += macro("GravRiverYearlyMax", f"{rv.mean_ft.max():+.1f}")
    bt = basins.set_index(["basin", "start"]).storage_change_af
    out += macro("ReportTucsonElevenFourteen", f"{bt.loc[('Tucson Basin', 2011)]:,.0f}")
    out += macro("ReportTucsonFourteenSixteen", f"{bt.loc[('Tucson Basin', 2014)]:,.0f}")
    out += macro("ReportAvraFourteenSixteen", f"{bt.loc[('Avra Valley', 2014)]:,.0f}")
    out += macro("SyPoolAnderson", f"{SY_POOL_ANDERSON:.2f}")
    ok = isy.dropna(subset=["implied_sy"])
    out += macro("ImpliedSyCount", len(ok))
    out += macro("ImpliedSyMin", f"{ok.implied_sy.min():.2f}" if len(ok) else "none")
    out += macro("ImpliedSyMax", f"{ok.implied_sy.max():.2f}" if len(ok) else "none")
    return out


def figure(summ, path):
    t = summ[summ.network == "tucson"]
    labels = [f"{a} to {b}" for a, b in t[["start", "end"]].drop_duplicates().itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(labels))
    for i, z in enumerate(zones.ZONES):
        s = t[t.zone == z]
        ax.errorbar(x + (i - 1) * 0.18, s.mean_ft, yerr=1.96 * s.se_ft, fmt="o", ms=6,
                    color=COLORS[z], lw=1.5, capsize=3, label=LABELS[z])
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Storage change (ft of water)", color=TEXT, fontsize=9)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)
    fig.legend(frameon=False, fontsize=8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    st, summ, basins, levels = build()
    isy = implied_sy(summ, levels)
    st.to_csv(GENERATED / "gravity_stations.csv", index=False, float_format="%.3f")
    summ.merge(isy[["network", "start", "end", "zone", "level_rise_ft", "implied_sy"]],
               how="left", on=["network", "start", "end", "zone"]).to_csv(
        GENERATED / "gravity_zone_intervals.csv", index=False, float_format="%.3f")
    basins.to_csv(GENERATED / "gravity_report_basins.csv", index=False)
    (GENERATED / "gravity_numbers.tex").write_text(numbers_tex(st, summ, basins, isy))
    figure(summ, FIGURES / "gravity_by_zone.pdf")
    print((GENERATED / "gravity_numbers.tex").read_text())
    print(isy[["start", "end", "zone", "mean_ft", "level_rise_ft", "implied_sy"]].round(2))


if __name__ == "__main__":
    main()
