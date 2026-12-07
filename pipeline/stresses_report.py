"""Ticket 02 outputs: 1940 to 2010 stresses per zone from the ADWR Tucson model.

Run with  python -m pipeline.stresses_report
Writes into publication/generated: stresses_1940_2010.csv,
specific_yield_by_zone.csv, adwr_budget_check.csv and stresses_numbers.tex,
and publication/figures/stresses_by_zone.pdf.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import adwr_model as am, fetch, zones  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
# Reference categorical slots in fixed order
SERIES = {
    "pumping": ("Pumping, all sectors", "#257de0"),
    "natural": ("Mountain front and channel recharge", "#f47230"),
    "effluent_reach": ("Recharge in the Santa Cruz effluent reach", "#00b894"),
    "incidental": ("Incidental and managed recharge", "#f2a600"),
}
LABELS = {"recharge": "Recharge zone (Avra Valley)", "urban": "Urban zone",
          "river": "River zone"}


def build():
    d = fetch.adwr_tucson_model()
    inp = d / "tuc2010" / "Input"
    m = am.load_model(inp)
    _, lat = am.cell_lonlat()
    zone = am.cell_zones()
    active = (m.bas6.ibound.array > 0).any(axis=0)
    rch = am.recharge_af(m)
    cls = am.mark_effluent_reach(am.classify_recharge(rch), zone, lat)
    wells = am.read_wells(inp / "tuc2010q10.wel")
    st = am.stresses(rch, cls, zone, wells, active)
    sy = am.specific_yield(m, zone)
    listing = am.listing_budget(d / "tuc2010" / "Output" / "gmres_solution.lst")
    appd = am.appendix_d(d / "report_no24_appendixD.txt")
    mfr_all = float(rch[1][cls == "mountain_front"].sum())
    return st, sy, listing, appd, mfr_all


def check_table(st, listing, appd) -> pd.DataFrame:
    tot = st.groupby(["year", "term"]).af.sum().unstack()
    ours = pd.DataFrame({
        "year": tot.index,
        "recharge_ours": tot.filter(like="recharge_").sum(axis=1).values,
        "pumping_ours": tot.filter(like="pumping_").sum(axis=1).values,
        "underflow_ours": tot["underflow_in"].values,
    })
    lst = listing[["year", "in_recharge", "out_wells", "in_wells"]].rename(columns={
        "in_recharge": "recharge_model_run", "out_wells": "pumping_model_run",
        "in_wells": "underflow_model_run"})
    rep = appd[["year", "recharge", "pumpage_out", "pumpage_in"]].rename(columns={
        "recharge": "recharge_report", "pumpage_out": "pumping_report",
        "pumpage_in": "underflow_report"})
    return ours.merge(lst, on="year").merge(rep, on="year", how="left")


def pct(a, b):
    return 100 * (a - b) / b


def numbers_tex(st, sy, chk, mfr_all) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/stresses_report.py. Do not edit.\n"
    run_r = pct(chk.recharge_ours, chk.recharge_model_run).abs()
    run_p = pct(chk.pumping_ours, chk.pumping_model_run).abs()
    rep_r = pct(chk.recharge_ours, chk.recharge_report).abs()
    rep_p = pct(chk.pumping_ours, chk.pumping_report).abs()
    out += macro("RunRechargeMaxPct", f"{run_r.max():.1f}")
    out += macro("RunPumpingMaxPct", f"{run_p.max():.1f}")
    out += macro("ReportRechargeMedianPct", f"{rep_r.median():.1f}")
    out += macro("ReportRechargeMaxPct", f"{rep_r.max():.0f}")
    out += macro("ReportPumpingMedianPct", f"{rep_p.median():.1f}")
    out += macro("ReportPumpingMaxPct", f"{rep_p.max():.0f}")
    out += macro("MountainFrontOurs", f"{mfr_all:,.0f}")
    out += macro("MountainFrontReport", f"{am.REPORT_MOUNTAIN_FRONT_AF:,}")
    for z, tag in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
        r = sy.set_index("zone").loc[z]
        out += macro(f"Sy{tag}Median", f"{r['median']:.2f}")
        out += macro(f"Sy{tag}Low", f"{r['p10']:.2f}")
        out += macro(f"Sy{tag}High", f"{r['p90']:.2f}")
    y = st[st.year == 2010]
    rec = y[y.term == "pumping_municipal_recovery"].af.sum()
    out += macro("RecoveryPumpingTwentyTen", f"{rec:,.0f}")
    inc_avra = y[(y.zone == "recharge") & (y.term == "recharge_incidental")].af.sum()
    out += macro("IncidentalRechargeAvraTwentyTen", f"{inc_avra:,.0f}")
    outside = st[(st.zone == "") & st.term.str.startswith("pumping_")].groupby("year").af.sum()
    allp = st[st.term.str.startswith("pumping_")].groupby("year").af.sum()
    out += macro("PumpingOutsideZonesPct", f"{100 * (outside / allp).loc[1985:2010].mean():.0f}")
    return out


def figure(st, path):
    s = st.copy()
    s["series"] = np.select(
        [s.term.str.startswith("pumping_"),
         s.term.isin(["recharge_mountain_front", "recharge_channel"]),
         s.term == "recharge_effluent_reach", s.term == "recharge_incidental"],
        ["pumping", "natural", "effluent_reach", "incidental"], default="")
    s = s[s.series != ""].groupby(["zone", "series", "year"]).af.sum() / 1000
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, z in zip(axes, zones.ZONES):
        for key, (label, color) in SERIES.items():
            if (z, key) in s.index.droplevel(2):
                v = s.loc[(z, key)]
                if v.abs().max() > 0:
                    ax.plot(v.index, v.values, color=color, lw=2, label=label)
        ax.set_title(LABELS[z], fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("Thousand acre feet per year", color=TEXT, fontsize=9)
    handles = [plt.Line2D([], [], color=c, lw=2) for _, c in SERIES.values()]
    fig.legend(handles, [lbl for lbl, _ in SERIES.values()], loc="lower center", ncol=4,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    GENERATED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    st, sy, listing, appd, mfr_all = build()
    chk = check_table(st, listing, appd)
    st.to_csv(GENERATED / "stresses_1940_2010.csv", index=False, float_format="%.0f")
    sy.to_csv(GENERATED / "specific_yield_by_zone.csv", index=False, float_format="%.3f")
    chk.to_csv(GENERATED / "adwr_budget_check.csv", index=False, float_format="%.0f")
    (GENERATED / "stresses_numbers.tex").write_text(numbers_tex(st, sy, chk, mfr_all))
    figure(st, FIGURES / "stresses_by_zone.pdf")
    print((GENERATED / "stresses_numbers.tex").read_text())


if __name__ == "__main__":
    main()
