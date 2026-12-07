"""Ticket 06 outputs: budget inputs, calibration and fitted parameters.

Run with  python -m pipeline.budget_report
(after levels_report, stresses_report, climate_report)
Writes into publication/generated: budget_inputs_1940_2010.csv,
adwr_interzone_flows.csv, budget_calibration.csv, budget_terms_1940_2010.csv,
budget_params.json, cap_zone_shares_2011_2024.csv and budget_numbers.tex, and
publication/figures/budget_calibration.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import adwr_model as am, budget as B, budget_inputs as bi, fetch  # noqa: E402
from pipeline import levels_report as lr, recharge as r  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
OBS, SIM = "#191919", "#257de0"
LABELS = {"recharge": "Recharge zone (Avra Valley)", "urban": "Urban zone", "river": "River zone"}


def build():
    d = fetch.adwr_tucson_model()
    inp = d / "tuc2010" / "Input"
    m = am.load_model(inp)
    _, lat = am.cell_lonlat()
    zone = am.cell_zones()
    ib = m.bas6.ibound.array
    active = (ib > 0).any(axis=0)
    rch = am.recharge_af(m)
    cls = am.mark_effluent_reach(am.classify_recharge(rch), zone, lat)
    wells = am.read_wells(inp / "tuc2010q10.wel")
    fac = am.facility_cells(bi.load_facilities(fetch.recharge_facilities()))
    st, excess = bi.model_terms(rch, cls, zone, wells, active, fac)
    fac_rch = bi.facility_recharge(excess, bi.physical(fetch.recharge_dashboard()))
    fz = r.facility_zones(fetch.recharge_facilities())
    deliv = pd.concat([r.cap_facility_deliveries(fetch.cap_monthly_reports()),
                       r.cap_facility_reports(fetch.cap_facility_reports(), range(2019, 2025))])
    share_2010 = bi.cap_model_share(rch, fac, zone, active)
    cap_shares = r.cap_zone_shares_by_year(deliv, fz, share_2010)

    clim = pd.read_csv(GENERATED / "climate_seasonal_by_zone.csv")
    nat_fit = bi.fit_natural(st[st.term == "recharge_channel"], clim)
    gages = bi.gage_annual(fetch.usgs_streamflow())
    eff_model = st[(st.term == "recharge_effluent_reach") & (st.zone == "river")].set_index("year").af
    eff_fit = bi.fit_effluent(eff_model, gages)
    inputs = bi.assemble(st, fac_rch, bi.predict_natural(nat_fit, clim),
                         bi.predict_effluent(eff_fit, gages))

    heads = am.read_formatted_heads(d / "tuc2010" / "Output" / am.HEAD_FILE)
    flows = am.interzone_flows(heads, zone, ib, m.dis.top.array, m.dis.botm.array, m.upw.hk.array)
    zh = am.zone_heads(heads, zone, ib, m.dis.botm.array)
    area_km2 = {z: float(((zone == z) & active).sum()) * am.CELL_FT ** 2 / am.FT3_PER_AF
                / B.ACRES_PER_KM2 for z in B.ZONES}

    lv, _ = lr.build_series()
    when = pd.to_datetime(lv.date)
    lv = lv[when.dt.year.between(*B.CAL)]
    weights = {z: B.measurement_weights(pd.to_datetime(lv[lv.zone == z].date).dt.month)
               for z in B.ZONES}

    sy = pd.read_csv(GENERATED / "specific_yield_by_zone.csv")
    s = B.setup_from_inputs(inputs, area_km2, flows, zh, sy, weights)
    levels = pd.read_csv(GENERATED / "levels_by_zone.csv")
    sy0 = sy.set_index("zone").loc[B.ZONES, "median"].values
    p, info = B.calibrate(s, levels, sy0)
    # revised budget (fixed after the failed test): k from ADWR transmissivity
    k_phys = am.link_response(heads, range(B.CAL[0], B.CAL[1] + 1, 5), zone, ib,
                              m.dis.top.array, m.dis.botm.array, m.upw.hk.array)
    k_fixed = np.array([k_phys.get(link, 0.0) for link in B.LINKS])
    p_rev, info_rev = B.calibrate(s, levels, sy0, k_fixed=k_fixed)
    # second revision (fixed after the diagnosis): fitted to the declustered series
    from pipeline import diagnosis_report as dr
    levels2 = dr.declustered_series(dr.well_table()[0])
    p_rev2, info_rev2 = B.calibrate(s, levels2, sy0)
    return dict(s=s, p=p, info=info, inputs=inputs, flows=flows, zh=zh, levels=levels,
                nat_fit=nat_fit, eff_fit=eff_fit, gages=gages, sy=sy, weights=weights,
                area_km2=area_km2, cap_shares=cap_shares, share_2010=share_2010,
                p_rev=p_rev, info_rev=info_rev, k_fixed=k_fixed,
                levels2=levels2, p_rev2=p_rev2, info_rev2=info_rev2)


def fit_stats(s, p, levels):
    obs, mask, _ = B.calibration_targets(s, levels)
    sim = B.observed_equivalent(s, B.run(s, p)["dH"])
    rows, cal = [], []
    for i, z in enumerate(B.ZONES):
        yrs = s.years[mask[:, i]]
        o, q = obs[mask[:, i], i], sim[mask[:, i], i]
        persist = np.r_[np.nan, o[:-1]]
        ok = ~np.isnan(persist)
        rows.append({"zone": z, "n": len(o), "r": np.corrcoef(o, q)[0, 1],
                     "rmse": np.sqrt(np.mean((o - q) ** 2)),
                     "rmse_persistence": np.sqrt(np.mean((o[ok] - persist[ok]) ** 2)),
                     "nse": 1 - np.sum((o - q) ** 2) / np.sum((o - o.mean()) ** 2),
                     "obs_total": o.sum(), "sim_total": q.sum()})
        cal.append(pd.DataFrame({"year": yrs, "zone": z, "observed_ft": o, "simulated_ft": q}))
    return pd.DataFrame(rows), pd.concat(cal, ignore_index=True)


def params_json(b, info=None) -> dict:
    s, info = b["s"], info if info is not None else b["info"]
    strip = lambda f: {k: v for k, v in f.items() if k != "design"}  # noqa: E731
    return {
        "calibration_years": list(B.CAL),
        "parameters": [{"name": n, "value": float(v), "low95": float(lo), "high95": float(hi),
                        "bound_low": float(bl), "bound_high": float(bh),
                        "on_bound": bool(np.isclose(v, bl) or np.isclose(v, bh))}
                       for n, v, lo, hi, bl, bh in zip(B.names(), info["x"], info["lo95"],
                                                       info["hi95"], info["lo"], info["hi"])],
        "link_anchors": {f"{a}->{b_ or 'rest'}": {"mean_flow_af": q, "mean_head_difference_ft": dd}
                         for (a, b_), (q, dd) in s.q_anchor.items()},
        "area_acres": dict(zip(B.ZONES, s.area_acres.tolist())),
        "measurement_weights": {z: list(w) for z, w in b["weights"].items()},
        "natural_recharge": {z: strip(f) for z, f in b["nat_fit"].items()},
        "effluent_reach": strip(b["eff_fit"]),
        "fit": {"n_obs": info["n_obs"], "cost": float(info["cost"]), "status": int(info["status"])},
    }


def numbers_tex(b, stats) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    s, p, info = b["s"], b["p"], b["info"]
    out = "% Written by pipeline/budget_report.py. Do not edit.\n"
    tag = {"recharge": "Recharge", "urban": "Urban", "river": "River"}
    st = stats.set_index("zone")
    for i, z in enumerate(B.ZONES):
        t = tag[z]
        out += macro(f"Sy{t}Fit", f"{p.sy[i]:.2f}")
        out += macro(f"N{t}Fit", f"{p.n[i]:+,.0f}")
        out += macro(f"Area{t}Acres", f"{s.area_acres[i]:,.0f}")
        out += macro(f"CalR{t}", f"{st.loc[z, 'r']:.2f}")
        out += macro(f"CalRmse{t}", f"{st.loc[z, 'rmse']:.2f}")
        out += macro(f"CalRmsePersist{t}", f"{st.loc[z, 'rmse_persistence']:.2f}")
        out += macro(f"CalNse{t}", f"{st.loc[z, 'nse']:.2f}")
        out += macro(f"CalObsTotal{t}", f"{st.loc[z, 'obs_total']:+.0f}")
        out += macro(f"CalSimTotal{t}", f"{st.loc[z, 'sim_total']:+.0f}")
        nf = b["nat_fit"][z]
        out += macro(f"NatRsq{t}", f"{nf['r2']:.2f}")
    k = dict(zip(B.names()[3:9], p.k))
    out += macro("KUrbanRiver", f"{k['k_urban_river']:,.0f}")
    out += macro("KZeroCount", sum(v < 1 for v in k.values()))
    out += macro("KOnBoundCount", sum(np.isclose(v, h) for v, h in zip(p.k, B.k_max(s))))
    a = s.q_anchor
    out += macro("FlowRiverToAvra", f"{-a[('recharge', 'river')][0]:,.0f}")
    fl = b["flows"]
    rr = fl[(fl["from"] == "recharge") & (fl["to"] == "river")].set_index("year").af
    out += macro("FlowRiverToAvraEightyFive", f"{-rr.loc[1985]:,.0f}")
    out += macro("FlowRiverToAvraTwentyTen", f"{-rr.loc[2010]:,.0f}")
    ef = b["eff_fit"]
    out += macro("EffluentForm", ef["form"])
    out += macro("EffluentRsq", f"{ef['r2']:.2f}")
    out += macro("EffluentFirstYear", ef["years"][0])
    out += macro("EffluentLastYear", ef["years"][1])
    cs = b["cap_shares"]
    out += macro("CapShareAvraTwentyTenModel", f"{100 * b['share_2010'].get('recharge', 0):.0f}")
    out += macro("CapShareAvraFifteen", f"{100 * cs.loc[2015, 'recharge']:.0f}")
    out += macro("CapShareAvraMin", f"{100 * cs.loc[2015:, 'recharge'].min():.0f}")
    out += macro("CapShareAvraMax", f"{100 * cs.loc[2015:, 'recharge'].max():.0f}")
    out += macro("CapShareAvraMinYear", int(cs.loc[2015:, 'recharge'].idxmin()))
    out += macro("CalObs", info["n_obs"])
    out += macro("CalParams", len(info["x"]))
    w = b["weights"]["urban"]
    out += macro("WeightPrevUrban", f"{w[0]:.2f}")
    out += macro("WeightSameUrban", f"{w[1]:.2f}")
    return out


def revised_tex(b, stats) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    p = b["p_rev"]
    st = stats.set_index("zone")
    out = ""
    for i, (z, t) in enumerate((("recharge", "Recharge"), ("urban", "Urban"), ("river", "River"))):
        out += macro(f"RevSy{t}", f"{p.sy[i]:.2f}")
        out += macro(f"RevN{t}", f"{p.n[i]:+,.0f}")
        out += macro(f"RevCalRmse{t}", f"{st.loc[z, 'rmse']:.2f}")
        out += macro(f"RevCalR{t}", f"{st.loc[z, 'r']:.2f}")
    k = dict(zip(B.names()[3:9], b["k_fixed"]))
    for name, tag in (("k_recharge_river", "RechargeRiver"), ("k_urban_river", "UrbanRiver"),
                      ("k_recharge_urban", "RechargeUrban"), ("k_recharge_rest", "RechargeRest"),
                      ("k_urban_rest", "UrbanRest"), ("k_river_rest", "RiverRest")):
        out += macro(f"KPhys{tag}", f"{k[name]:,.0f}")
    return out


def revised2_tex(b, stats) -> str:
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    p, info = b["p_rev2"], b["info_rev2"]
    st = stats.set_index("zone")
    out = ""
    for i, (z, t) in enumerate((("recharge", "Recharge"), ("urban", "Urban"), ("river", "River"))):
        out += macro(f"RevTwoSy{t}", f"{p.sy[i]:.2f}")
        out += macro(f"RevTwoN{t}", f"{p.n[i]:+,.0f}")
        out += macro(f"RevTwoCalRmse{t}", f"{st.loc[z, 'rmse']:.2f}")
        out += macro(f"RevTwoCalR{t}", f"{st.loc[z, 'r']:.2f}")
        out += macro(f"RevTwoCalObs{t}", f"{st.loc[z, 'obs_total']:+.0f}")
        out += macro(f"RevTwoCalSim{t}", f"{st.loc[z, 'sim_total']:+.0f}")
        out += macro(f"RevTwoCalPersist{t}", f"{st.loc[z, 'rmse_persistence']:.2f}")
    k = p.k
    hit = [n for n, x, lo, hi in zip(B.names(), info["x"], info["lo"], info["hi"])
           if np.isclose(x, lo) or np.isclose(x, hi)]
    out += macro("RevTwoKNonzero", int((k > 1).sum()))
    out += macro("RevTwoBoundCount", len(hit))
    return out


def figure(cal, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, z in zip(axes, B.ZONES):
        c = cal[cal.zone == z].sort_values("year")
        ax.plot(c.year, c.observed_ft.cumsum(), color=OBS, lw=2, label="Measured (median well)")
        ax.plot(c.year, c.simulated_ft.cumsum(), color=SIM, lw=2, ls=(0, (4, 2)), label="Budget")
        ax.set_title(LABELS[z], fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel("Water level change since 1984 (ft)", color=TEXT, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    b = build()
    stats, cal = fit_stats(b["s"], b["p"], b["levels"])
    terms, ds = B.budget_table(b["s"], b["p"])
    b["inputs"].to_csv(GENERATED / "budget_inputs_1940_2010.csv", index=False, float_format="%.0f")
    b["flows"].to_csv(GENERATED / "adwr_interzone_flows.csv", index=False, float_format="%.0f")
    cal.to_csv(GENERATED / "budget_calibration.csv", index=False, float_format="%.3f")
    terms.merge(ds, on=["year", "zone"]).to_csv(GENERATED / "budget_terms_1940_2010.csv",
                                                 index=False, float_format="%.2f")
    b["cap_shares"].rename_axis("year").to_csv(GENERATED / "cap_zone_shares_2011_2024.csv",
                                               float_format="%.4f")
    (GENERATED / "budget_params.json").write_text(json.dumps(params_json(b), indent=1))
    (GENERATED / "budget_params_revised.json").write_text(
        json.dumps(params_json(b, b["info_rev"]), indent=1))
    stats_rev, cal_rev = fit_stats(b["s"], b["p_rev"], b["levels"])
    cal_rev.to_csv(GENERATED / "budget_calibration_revised.csv", index=False, float_format="%.3f")
    b["levels2"].to_csv(GENERATED / "levels_by_zone_declustered.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_params_revised2.json").write_text(
        json.dumps(params_json(b, b["info_rev2"]), indent=1))
    stats_rev2, cal_rev2 = fit_stats(b["s"], b["p_rev2"], b["levels2"])
    cal_rev2.to_csv(GENERATED / "budget_calibration_revised2.csv", index=False, float_format="%.3f")
    (GENERATED / "budget_numbers.tex").write_text(numbers_tex(b, stats) + revised_tex(b, stats_rev)
        + revised2_tex(b, stats_rev2))
    figure(cal, FIGURES / "budget_calibration.pdf")
    print(stats.round(2).to_string())
    print((GENERATED / "budget_numbers.tex").read_text())


if __name__ == "__main__":
    main()
