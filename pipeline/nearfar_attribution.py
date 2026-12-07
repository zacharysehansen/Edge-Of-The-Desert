"""What drives ADWR's model's excess rise far from the Avra Valley facilities.

Run with  python -m pipeline.nearfar_attribution  (after nearfar_report).
A diagnosis, not a test. Rules fixed before the run in the publication
(results, "What drives the excess far from the facilities", commit e6aee80).

Runs, each scored by nearfar_report's distance bands:
- base: the test run of adwr_model_report (zone total scaling of wells).
- hold2010: ADWR's 2010 recharge and wells repeated unchanged 2011 to 2024.
- sector: test inputs, each well scaled by its own sector's pumping in its zone
  (stresses_2011_2024.csv) instead of its zone's total.
- sector_farm2010: sector, with recharge zone farm pumping held at the model's
  2010 amount.
Also the recharge and pumping MODFLOW receives in the recharge zone each year
2005 to 2024 in the base run.

Readings (fixed): hold2010 explains the far excess if it shows at least half
of the base excess in the 4 to 8 and 8+ mile bands. Farm pumping is the main
reason in a band if sector minus sector_farm2010 is at least half of sector's
excess in that band.

Writes publication/generated/attribution_bands.csv, attribution_stresses.csv,
attribution_numbers.tex and publication/figures/attribution.pdf.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import adwr_model as am, adwr_model_report as amr, adwr_run as R  # noqa: E402
from pipeline import budget as B, diagnosis_report as dr, fetch  # noqa: E402
from pipeline import nearfar_report as nf, validation as V  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

RUNS = ("base", "hold2010", "sector", "sector_farm2010")
LABELS = {"base": "Test inputs, wells scaled by zone total",
          "hold2010": "ADWR's 2010 inputs held",
          "sector": "Test inputs, wells scaled by sector",
          "sector_farm2010": "By sector, Avra farm pumping held at 2010"}
COLORS = {"base": "#7a4fc9", "hold2010": "#f47230", "sector": "#257de0",
          "sector_farm2010": "#2a9d8f"}
TAG_SECTOR = am.SECTORS


def well_sectors(m, src: Path) -> np.ndarray:
    """Sector of each row of the 2010 well list, in file order."""
    w = am.read_wells(src / "tuc2010q10.wel")
    w = w[w.year == R.LAST_MODEL_YEAR].reset_index(drop=True)
    w10 = m.wel.stress_period_data[R.LAST_MODEL_YEAR - am.FIRST_YEAR]
    assert len(w) == len(w10), (len(w), len(w10))
    assert (w.row.values == w10["i"]).all() and (w.col.values == w10["j"]).all()
    assert np.allclose(w.ft3_per_day.values, w10["flux"], rtol=1e-4, atol=1e-3)
    return w.tag.map(TAG_SECTOR).fillna("industrial_other").values


def sector_wells(base, sectors, pump: dict, year: int, notes: list):
    """Each pumping well scaled by its (zone, sector) total; pump maps it to af."""
    w = base.wel2010.copy()
    z = base.zone[w["i"], w["j"]]
    out_af = -w["flux"] * R.days(R.LAST_MODEL_YEAR) / am.FT3_PER_AF
    for (zz, sec), af in pump.items():
        msk = (z == zz) & (sectors == sec) & (w["flux"] < 0)
        s = out_af[msk].sum()
        if s > 0:
            w["flux"][msk] *= af / s * R.days(R.LAST_MODEL_YEAR) / R.days(year)
        elif af > 0:
            notes.append(f"{year}: no 2010 {sec} wells in zone {zz or 'rest'}; {af:,.0f} af dropped")
    return w


def sector_totals(farm2010: float | None = None) -> dict:
    st = pd.read_csv(GENERATED / "stresses_2011_2024.csv", keep_default_na=False)
    p = st[st.term.str.startswith("pumping_")]
    out = {}
    for r in p.itertuples():
        out.setdefault(int(r.year), {})[(r.zone, r.term.removeprefix("pumping_"))] = r.af
    if farm2010 is not None:
        for y in out:
            out[y][("recharge", "agriculture")] = farm2010
    return out


def run_one(name, src, m, base, ti, sectors, notes):
    if name == "hold2010":
        r10 = base.r2010.copy()
        kw = dict(recharge_fn=lambda y, t: (r10, []), wells_fn=lambda y, t: base.wel2010.copy())
    elif name.startswith("sector"):
        farm = None
        if name == "sector_farm2010":
            farm = float((-base.wel2010["flux"][(base.zone[base.wel2010["i"], base.wel2010["j"]]
                                                == "recharge") & (sectors == "agriculture")]).sum()
                         * R.days(R.LAST_MODEL_YEAR) / am.FT3_PER_AF)
        tot = sector_totals(farm)
        kw = dict(wells_fn=lambda y, t: sector_wells(base, sectors, tot[y], y, notes))
    else:
        kw = {}
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        notes += R.build(base, ti, ws, src, **kw)
        R.run(ws)
        h = R.heads(ws)
    ib, botm = m.bas6.ibound.array, m.dis.botm.array
    return {y: R.top_wet(a, ib, botm) for y, a in h.items()}


def band_table(tw, ch, mi, rz):
    wc = amr.well_changes(tw, ch)
    w = wc[(wc.zone == "recharge") & wc.year.between(*V.TEST)].copy()
    w["band"] = nf.band_of(w.mi_to_cap)
    g = w.groupby(["band", "year"], observed=True)
    obs, sim = g.rise_ft.median().groupby("band", observed=True).sum(), \
        g.sim_ft.median().groupby("band", observed=True).sum()
    dh = tw[V.TEST[1]] - tw[2010]
    rows = []
    for (lo, hi), lab in zip(zip(nf.BANDS[:-1], nf.BANDS[1:]), nf.BAND_LABELS):
        cells = rz & (mi >= lo) & (mi < hi)
        rows.append({"band": lab, "observed_ft": obs.get(lab, np.nan),
                     "simulated_ft": sim.get(lab, np.nan),
                     "cell_mean_dh_ft": float(np.nanmean(dh[cells]))})
    t = pd.DataFrame(rows)
    t["excess_ft"] = t.simulated_ft - t.observed_ft
    return t


def stress_steps(m, base, ti, rz):
    """Recharge and pumping MODFLOW gets in the recharge zone (af), base run."""
    rch = am.recharge_af(m)
    z = base.zone
    rows = []
    for y in range(2005, R.LAST_MODEL_YEAR + 1):
        k = y - am.FIRST_YEAR
        w = m.wel.stress_period_data[k]
        inz = (z[w["i"], w["j"]] == "recharge") & (w["flux"] < 0)
        rows.append({"year": y, "recharge_af": rch[k][rz].sum(),
                     "pumping_af": -w["flux"][inz].sum() * R.days(y) / am.FT3_PER_AF})
    tot = R.totals_by_year(ti, range(V.TEST[0], V.TEST[1] + 1))
    for y, t in tot.items():
        t = R.held_terms(t)
        r_af, _ = base.recharge_af(t)
        w = base.wells({zz: v for (zz, term), v in t.items() if term == "pumping"}, y)
        inz = (z[w["i"], w["j"]] == "recharge") & (w["flux"] < 0)
        rows.append({"year": y, "recharge_af": r_af[rz].sum(),
                     "pumping_af": -w["flux"][inz].sum() * R.days(y) / am.FT3_PER_AF})
    s = pd.DataFrame(rows)
    s["net_af"] = s.recharge_af - s.pumping_af
    return s


def numbers_tex(bands: pd.DataFrame, steps: pd.DataFrame, farm2010: float, notes) -> str:
    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    out = "% Written by pipeline/nearfar_attribution.py. Do not edit.\n"
    rtag = {"base": "Base", "hold2010": "Hold", "sector": "Sector", "sector_farm2010": "Farm"}
    for (run, lab), b in bands.set_index(["run", "band"]).iterrows():
        bt = nf.BAND_TAGS[nf.BAND_LABELS.index(lab)]
        out += mac(f"Attr{rtag[run]}{bt}Excess", f"{b.excess_ft:+.0f}")
        out += mac(f"Attr{rtag[run]}{bt}Cell", f"{b.cell_mean_dh_ft:+.0f}")
    bt = bands.set_index(["run", "band"]).excess_ft
    far = nf.BAND_LABELS[2:]
    hold_share = bt.loc["hold2010"].loc[far].sum() / bt.loc["base"].loc[far].sum()
    out += mac("AttrHoldShareFar", f"{100 * hold_share:.0f}")
    out += mac("AttrHoldExplainsFar", "yes" if hold_share >= 0.5 else "no")
    for lab, tag in zip(nf.BAND_LABELS, nf.BAND_TAGS):
        farm = bt.loc[("sector", lab)] - bt.loc[("sector_farm2010", lab)]
        share = farm / bt.loc[("sector", lab)]
        out += mac(f"AttrFarmEffect{tag}", f"{farm:+.1f}")
        out += mac(f"AttrFarmShare{tag}", f"{100 * share:.0f}")
        out += mac(f"AttrFarmMain{tag}", "yes" if share >= 0.5 else "no")
    out += mac("AttrFarmTwentyTen", f"{farm2010:,.0f}")
    st = pd.read_csv(GENERATED / "stresses_2011_2024.csv", keep_default_na=False)
    fa = st[(st.zone == "recharge") & (st.term == "pumping_agriculture")].set_index("year").af
    out += mac("AttrFarmTestMean", f"{fa.mean():,.0f}")
    out += mac("AttrFarmTestFirst", f"{fa.iloc[0]:,.0f}")
    out += mac("AttrFarmTestLast", f"{fa.iloc[-1]:,.0f}")
    s = steps.set_index("year")
    for y in (2010, 2011):
        tag = {2010: "TwentyTen", 2011: "TwentyEleven"}[y]
        for c, n in (("recharge_af", "Recharge"), ("pumping_af", "Pumping"), ("net_af", "Net")):
            out += mac(f"AttrStep{n}{tag}", f"{s.loc[y, c]:,.0f}")
    out += mac("AttrNetMeanCal", f"{s.loc[2005:2010, 'net_af'].mean():,.0f}")
    out += mac("AttrNetMeanTest", f"{s.loc[2011:2024, 'net_af'].mean():,.0f}")
    out += mac("AttrNotes", len(notes))
    return out


def figure(series: dict, ch, path):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
    for ax, lab in zip(axes, nf.BAND_LABELS):
        ax.axvspan(V.TEST[0] - 0.5, V.TEST[1] + 0.5, color="#ececec", lw=0)
        first = True
        for run, ser in series.items():
            t = ser[ser.band == lab].set_index("year").reindex(range(2005, V.TEST[1] + 1))
            if first:
                ax.plot(t.index, t.observed_ft.fillna(0).cumsum(), color="#191919", lw=2,
                        label="Measured")
                first = False
            ax.plot(t.index, t.simulated_ft.fillna(0).cumsum(), color=COLORS[run], lw=1.6,
                    ls=(0, (4, 2)), label=LABELS[run])
        ax.set_title(lab, fontsize=9, color="#191919", loc="left")
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0].set_ylabel("Water level change since 2004 (ft)", color="#191919", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    src, m, zone, base, ti = amr.setup()
    sectors = well_sectors(m, src)
    ch, _ = dr.well_table()
    mi = nf.cell_miles(nf.facility_xy())
    active = (m.bas6.ibound.array > 0).any(axis=0)
    rz = (zone == "recharge") & active
    farm2010 = float((-base.wel2010["flux"][(zone[base.wel2010["i"], base.wel2010["j"]]
                                             == "recharge") & (sectors == "agriculture")]).sum()
                     * R.days(R.LAST_MODEL_YEAR) / am.FT3_PER_AF)
    tabs, series, notes = [], {}, []
    for run in RUNS:
        tw = run_one(run, src, m, base, ti, sectors, notes)
        tabs.append(band_table(tw, ch, mi, rz).assign(run=run))
        wc = amr.well_changes(tw, ch)
        w = wc[(wc.zone == "recharge") & wc.year.between(2005, V.TEST[1])].copy()
        w["band"] = nf.band_of(w.mi_to_cap)
        g = w.groupby(["band", "year"], observed=True)
        series[run] = pd.DataFrame({"observed_ft": g.rise_ft.median(),
                                    "simulated_ft": g.sim_ft.median()}).reset_index()
        print(run, "done")
    bands = pd.concat(tabs, ignore_index=True)
    steps = stress_steps(m, base, ti, rz)
    bands.to_csv(GENERATED / "attribution_bands.csv", index=False, float_format="%.2f")
    steps.to_csv(GENERATED / "attribution_stresses.csv", index=False, float_format="%.0f")
    (GENERATED / "attribution_numbers.tex").write_text(numbers_tex(bands, steps, farm2010, notes))
    figure(series, ch, FIGURES / "attribution.pdf")
    pd.set_option("display.width", 200)
    print("notes:", sorted(set(n.split(": ", 1)[1] for n in notes))[:10])
    print(bands.round(1).to_string())
    print(steps.round(0).to_string())
    print((GENERATED / "attribution_numbers.tex").read_text())


if __name__ == "__main__":
    main()
