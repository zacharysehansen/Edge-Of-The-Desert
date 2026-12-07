"""Ticket 04 outputs: winter and summer climate per zone, 1896 to 2024.

Run with  python -m pipeline.climate_report
Writes into publication/generated: climate_seasonal_by_zone.csv,
climate_station_check.csv and climate_numbers.tex, and
publication/figures/climate_by_zone.pdf.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import climate as c, fetch, zones  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
COLORS = {"recharge": "#257de0", "urban": "#f47230", "river": "#00b894"}
LABELS = {"recharge": "Recharge zone", "urban": "Urban zone", "river": "River zone"}
REPLAY_YEARS = 10


def build():
    zm = pd.read_csv(fetch.prism_zones())
    seasonal = c.seasonal(zm)
    st = c.ghcn_monthly(fetch.ghcn_station().read_text())
    pr = pd.read_csv(fetch.prism_station())
    s1 = c.seasonal(st.assign(site="station"), by=("site",))
    s2 = c.seasonal(pr.assign(site="prism"), by=("site",))
    chk = s1.drop(columns="site").merge(s2.drop(columns="site"), on="model_year",
                                        suffixes=("_station", "_prism"))
    monthly = st.merge(pr, on=["year", "month"], suffixes=("_station", "_prism")).dropna()
    return seasonal, chk, monthly


def numbers_tex(seasonal, chk, monthly) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/climate_report.py. Do not edit.\n"
    out += macro("StationYears", len(chk))
    out += macro("StationFirstYear", int(chk.model_year.min()))
    for v, tag in (("winter_ppt", "WinterPpt"), ("summer_ppt", "SummerPpt")):
        a, b = chk[f"{v}_station"], chk[f"{v}_prism"]
        out += macro(f"Station{tag}R", f"{a.corr(b):.2f}")
        out += macro(f"Station{tag}BiasPct", f"{100 * (b.sum() - a.sum()) / a.sum():+.0f}")
    for v, tag in (("winter_tmean", "WinterT"), ("summer_tmean", "SummerT")):
        a, b = chk[f"{v}_station"], chk[f"{v}_prism"]
        out += macro(f"Station{tag}R", f"{a.corr(b):.2f}")
        out += macro(f"Station{tag}Bias", f"{(b - a).mean():+.1f}")
    out += macro("StationMonthlyPptR", f"{monthly.ppt_station.corr(monthly.ppt_prism):.2f}")
    m = seasonal.groupby("zone")[["winter_ppt", "summer_ppt"]].mean()
    for z, tag in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
        out += macro(f"WinterPpt{tag}", f"{m.loc[z, 'winter_ppt']:.0f}")
        out += macro(f"SummerPpt{tag}", f"{m.loc[z, 'summer_ppt']:.0f}")
    y0, y1, p = c.driest_window(seasonal, REPLAY_YEARS)
    tot = (seasonal.assign(p=seasonal.winter_ppt + seasonal.summer_ppt)
           .groupby("model_year").p.mean())
    roll = tot.rolling(REPLAY_YEARS).mean()
    out += macro("ReplayStart", y0)
    out += macro("ReplayEnd", y1)
    out += macro("ReplayYears", REPLAY_YEARS)
    out += macro("ReplayPpt", f"{p:.0f}")
    out += macro("LongTermPpt", f"{tot.mean():.0f}")
    out += macro("ReplayPct", f"{100 * p / tot.mean():.0f}")
    out += macro("ReplayIsDriestInRecord", "yes" if abs(roll.min() - p) < 1e-9 else "no")
    for L, tag in ((5, "Five"), (7, "Seven")):
        r = tot.rolling(L).mean()
        out += macro(f"Driest{tag}YearStart", int(r.idxmin()) - L + 1)
    out += macro("ClimateFirstYear", int(seasonal.model_year.min()))
    out += macro("ClimateLastYear", int(seasonal.model_year.max()))
    return out


def figure(seasonal, path):
    y0, y1, _ = c.driest_window(seasonal, REPLAY_YEARS)
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    for ax, var, title in ((axes[0], "winter_ppt", "Winter (November to April)"),
                           (axes[1], "summer_ppt", "Summer (May to October)")):
        ax.axvspan(y0 - 0.5, y1 + 0.5, color="#ececec", lw=0)
        for z in zones.ZONES:
            s = seasonal[seasonal.zone == z]
            ax.plot(s.model_year, s[var], color=COLORS[z], lw=1.2, label=LABELS[z])
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_ylabel("Precipitation (mm)", color=TEXT, fontsize=9)
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].text(y0, axes[0].get_ylim()[1], " drought replay", va="top", fontsize=8, color=TEXT2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    seasonal, chk, monthly = build()
    seasonal.to_csv(GENERATED / "climate_seasonal_by_zone.csv", index=False, float_format="%.2f")
    chk.to_csv(GENERATED / "climate_station_check.csv", index=False, float_format="%.2f")
    (GENERATED / "climate_numbers.tex").write_text(numbers_tex(seasonal, chk, monthly))
    figure(seasonal, FIGURES / "climate_by_zone.pdf")
    print((GENERATED / "climate_numbers.tex").read_text())


if __name__ == "__main__":
    main()
