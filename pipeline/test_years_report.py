"""Ticket 03 outputs: pumping and physical recharge per zone, 2011 to 2024.

Run with  python -m pipeline.test_years_report  (after pipeline.stresses_report)
Writes into publication/generated: stresses_2011_2024.csv, recharge_side_series.csv,
recharge_facility_zones.csv, splice_check.csv and test_years_numbers.tex, and
publication/figures/stresses_1985_2024.pdf.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import ama_supply as a, fetch, recharge as r, zones  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
SERIES = {"pumping": ("Pumping", "#257de0"), "recharge": ("Managed and incidental recharge", "#f47230")}
LABELS = {"recharge": "Recharge zone (Avra Valley)", "urban": "Urban zone", "river": "River zone"}


def build():
    st02 = pd.read_csv(GENERATED / "stresses_1940_2010.csv").fillna({"zone": ""})
    sd = a.load_tucson(fetch.ama_supply_demand())
    ama = a.sector_pumping(sd)
    shares = a.zone_shares(st02)
    pump = a.zone_pumping(ama, shares)

    dash = r.load_dashboard(fetch.recharge_dashboard())
    fz = r.facility_zones(fetch.recharge_facilities())
    deliv = r.cap_facility_deliveries(fetch.cap_monthly_reports())
    cap_sh, eff_sh = r.cap_zone_shares(deliv, fz), r.effluent_constructed_shares(fz)
    cap_deliv = pd.concat([r.cap_facility_deliveries(fetch.cap_monthly_reports()),
                           r.cap_facility_reports(fetch.cap_facility_reports(), range(2019, 2025))])
    phys = r.extend(r.physical_storage(dash), cap_deliv.groupby("year").af.sum())
    usf = r.zone_recharge(phys.loc[2011:2024], cap_sh, eff_sh)
    inc = r.zone_incidental(r.incidental(sd), shares)
    st03 = pd.concat([pump, usf, inc], ignore_index=True)

    # splice: the same rules applied to 2005 to 2010 against the ADWR model
    usf_old = r.zone_recharge(phys.loc[2005:2010], cap_sh, eff_sh)
    inc_old = r.zone_incidental(r.incidental(sd, years=(2005, 2010)), shares, years=(2005, 2010))
    ours = pd.concat([usf_old, inc_old]).groupby("zone").af.sum() / 6
    m = st02[st02.year.between(2005, 2010) & st02.term.isin(
        ["recharge_incidental", "recharge_effluent_reach"])].groupby("zone").af.sum() / 6
    pump_spl = a.splice(ama, a.model_sector_pumping(st02))
    rech_spl = pd.DataFrame({"ours_af_per_year": ours, "model_af_per_year": m}).fillna(0.0)
    rech_spl["ratio"] = rech_spl.ours_af_per_year / rech_spl.model_af_per_year
    side = r.side_series(dash)
    return st02, st03, fz, cap_sh, eff_sh, phys, pump_spl, rech_spl, side


def numbers_tex(st02, st03, cap_sh, eff_sh, phys, pump_spl, rech_spl, side) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/test_years_report.py. Do not edit.\n"
    sp = pump_spl.set_index("sector")
    for s, tag in (("municipal", "Municipal"), ("municipal_recovery", "Recovery"),
                   ("agriculture", "Agriculture"), ("mining", "Mining"),
                   ("industrial_other", "IndustrialOther")):
        out += macro(f"Splice{tag}", f"{sp.loc[s, 'ratio_median']:.2f}")
    rs = rech_spl.reindex(["recharge", "urban", "river"])
    for z, tag in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
        out += macro(f"RechargeSplice{tag}", f"{rs.loc[z, 'ratio']:.2f}")
    out += macro("CapShareRechargeZone", f"{100 * cap_sh.get('recharge', 0):.0f}")
    out += macro("CapShareRiverZone", f"{100 * cap_sh.get('river', 0):.0f}")
    out += macro("CapStorageToDelivered", f"{phys.attrs['cap_storage_to_delivered']:.2f}")
    for y, tag in ((2021, "TwentyTwentyOne"), (2023, "TwentyTwentyThree")):
        out += macro(f"CapStorage{tag}", f"{phys.loc[y, 'cap_constructed']:,.0f}")
    out += macro("EffluentShareRiverZone", f"{100 * eff_sh.get('river', 0):.0f}")
    t = st03[st03.year.between(2011, 2024)]
    p = t[t.term.str.startswith("pumping_")].groupby("zone").af.sum() / 14
    rc = t[t.term.str.startswith("recharge_")].groupby("zone").af.sum() / 14
    for z, tag in (("recharge", "Recharge"), ("urban", "Urban"), ("river", "River")):
        out += macro(f"MeanPumping{tag}", f"{p.get(z, 0):,.0f}")
        out += macro(f"MeanRecharge{tag}", f"{rc.get(z, 0):,.0f}")
    reach = st02[st02.year.between(2005, 2010) & (st02.term == "recharge_effluent_reach")].af.sum() / 6
    out += macro("ModelEffluentReachMean", f"{reach:,.0f}")
    out += macro("ReportedManagedEffluentMean", f"{phys.loc[2005:2010, 'effluent_managed'].mean():,.0f}")
    out += macro("RechargeTotalOursMean", f"{rech_spl.ours_af_per_year.sum():,.0f}")
    out += macro("RechargeTotalModelMean", f"{rech_spl.model_af_per_year.sum():,.0f}")
    out += macro("CreditsUSFTwentyNineteen",
                 f"{side.loc[2019, 'long_term_storage_credits_usfs']:,.0f}")
    return out


def figure(st02, st03, path):
    def agg(st):
        s = st.assign(kind=st.term.str.split("_").str[0])
        s = s[s.term.str.startswith("pumping_") | s.term.isin(
            ["recharge_incidental", "recharge_effluent_reach"]) | s.term.str.startswith(
            ("recharge_usf_", "recharge_incidental_"))]
        return s.groupby(["zone", "kind", "year"]).af.sum() / 1000

    old, new = agg(st02[st02.year >= 1985]), agg(st03)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, z in zip(axes, zones.ZONES):
        ax.axvspan(2010.5, 2024.5, color="#ececec", lw=0)
        for key, (label, color) in SERIES.items():
            for src, ls in ((old, "-"), (new, (0, (4, 2)))):
                if (z, key) in src.index.droplevel(2):
                    v = src.loc[(z, key)]
                    ax.plot(v.index, v.values, color=color, lw=2, ls=ls)
        ax.set_title(LABELS[z], fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("Thousand acre feet per year", color=TEXT, fontsize=9)
    handles = [plt.Line2D([], [], color=c, lw=2) for _, c in SERIES.values()]
    handles += [plt.Line2D([], [], color=TEXT2, lw=2), plt.Line2D([], [], color=TEXT2, lw=2, ls=(0, (4, 2)))]
    labels = [lbl for lbl, _ in SERIES.values()] + ["ADWR model", "ADWR reported totals, split by zone"]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    st02, st03, fz, cap_sh, eff_sh, phys, pump_spl, rech_spl, side = build()
    st03.to_csv(GENERATED / "stresses_2011_2024.csv", index=False, float_format="%.0f")
    side.to_csv(GENERATED / "recharge_side_series.csv", float_format="%.0f")
    fz.to_csv(GENERATED / "recharge_facility_zones.csv", index=False)
    pd.concat([pump_spl.assign(kind="pumping"),
               rech_spl.reset_index().assign(kind="recharge_2005_2010")]).to_csv(
        GENERATED / "splice_check.csv", index=False, float_format="%.3f")
    (GENERATED / "test_years_numbers.tex").write_text(
        numbers_tex(st02, st03, cap_sh, eff_sh, phys, pump_spl, rech_spl, side))
    figure(st02, st03, FIGURES / "stresses_1985_2024.pdf")
    print((GENERATED / "test_years_numbers.tex").read_text())
    print(rech_spl.round(2))


if __name__ == "__main__":
    main()
