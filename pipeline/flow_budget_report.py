"""Where the water goes in Avra Valley in ADWR's model, and the edge it drains to.

Run with  python -m pipeline.flow_budget_report  (after nearfar_attribution);
add --numbers to rewrite only the numbers from the saved tables.
A diagnosis, nothing refit (ticket 21, next steps 1 and 2).

1. Water budget of the recharge zone each year 2000 to 2024 for two runs, the
   base test run and the run with ADWR's 2010 inputs held: recharge, wells,
   evapotranspiration, fixed heads, net flow to the urban zone, the river zone
   and the rest of the model, and storage change (all acre feet a year, from
   MODFLOW's cell by cell flows).
2. The fixed head (CHD) cells nearest Avra Valley, the north outlet toward
   Pinal County: their heads in ADWR's files 1940 to 2010 (held at 2010 after
   that) against the measured water level change of wells within OUTLET_MI
   miles of them, and the flow MODFLOW sends out through them each year.

Writes publication/generated/flow_budget.csv, outlet_levels.csv, outlet_wells.txt,
flow_budget_numbers.tex and publication/figures/flow_budget.pdf.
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

from pipeline import adwr_model as am, adwr_model_report as amr, adwr_run as R  # noqa: E402
from pipeline import diagnosis_report as dr  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

YEARS = (2000, 2024)
OUTLET_MI = 4.0  # nearest radius with wells measured in the test years
MIN_OUTLET_WELLS = 2
ZCODE = {"recharge": 1, "urban": 2, "river": 3, "": 4}
TERMS = {"STORAGE": "storage", "CONSTANT HEAD": "fixed_head", "WELLS": "wells",
         "RECHARGE": "recharge", "ET": "et"}


def run(kind, src, base, ti):
    kw = {}
    if kind == "hold2010":
        r10 = base.r2010.copy()
        kw = dict(recharge_fn=lambda y, t: (r10, []), wells_fn=lambda y, t: base.wel2010.copy())
    tmp = tempfile.TemporaryDirectory()
    ws = Path(tmp.name)
    R.build(base, ti, ws, src, save_budget=True, **kw)
    R.run(ws)
    return tmp, ws


def zone_budget(ws: Path, zone2d: np.ndarray, ibound, outlet: np.ndarray) -> pd.DataFrame:
    import flopy

    cbf = flopy.utils.CellBudgetFile(str(ws / "budget.cbc"))
    names = {n.decode().strip(): n for n in cbf.get_unique_record_names()}
    zc = np.vectorize(ZCODE.get)(zone2d)
    nlay = ibound.shape[0]
    z3 = np.where(ibound != 0, np.broadcast_to(zc, ibound.shape), 0)
    rz = z3 == 1
    rows = []
    for kstp, kper in cbf.get_kstpkper():
        y = am.FIRST_YEAR + kper
        if not (YEARS[0] <= y <= YEARS[1]):
            continue
        f = R.days(y) / am.FT3_PER_AF
        rec = {"year": y}

        def get(name):
            d = cbf.get_data(text=names[name], kstpkper=(kstp, kper), full3D=True)[0]
            return np.ma.filled(np.asarray(d, dtype=float), 0.0) if np.ma.isMaskedArray(d) else d

        for n, col in TERMS.items():
            if n in names:
                a = get(n)
                if a.ndim == 2:
                    a = np.broadcast_to(a, (nlay,) + a.shape) * (np.arange(nlay) == 0)[:, None, None]
                rec[col] = float(a[rz].sum()) * f
        if "CONSTANT HEAD" in names:
            ch = get("CONSTANT HEAD")
            rec["outlet_fixed_head"] = float(ch[:, outlet].sum()) * f
        frf, fff = get("FLOW RIGHT FACE"), get("FLOW FRONT FACE")
        for other, code in (("urban", 2), ("river", 3), ("rest", 4), ("inactive", 0)):
            out = 0.0
            # flow right face: positive from (i,j) to (i,j+1)
            a, b = z3[:, :, :-1], z3[:, :, 1:]
            out += frf[:, :, :-1][(a == 1) & (b == code)].sum()
            out -= frf[:, :, :-1][(a == code) & (b == 1)].sum()
            a, b = z3[:, :-1, :], z3[:, 1:, :]
            out += fff[:, :-1, :][(a == 1) & (b == code)].sum()
            out -= fff[:, :-1, :][(a == code) & (b == 1)].sum()
            rec[f"net_out_to_{other}"] = float(out) * f
        rows.append(rec)
    return pd.DataFrame(rows)


def outlet_cells(m, zone2d):
    """Fixed head columns within 3 miles of the recharge zone (the north outlet)."""
    d = pd.DataFrame(m.chd.stress_period_data[R.LAST_MODEL_YEAR - am.FIRST_YEAR])
    d = d[d.k == 0]
    rz = np.argwhere(zone2d == "recharge")
    mi = [np.min(np.hypot(rz[:, 0] - i, rz[:, 1] - j)) * am.CELL_FT / 5280
          for i, j in zip(d.i, d.j)]
    d = d[np.array(mi) <= 3.0]
    mask = np.zeros(zone2d.shape, bool)
    mask[d.i.values, d.j.values] = True
    return mask, d[["i", "j"]].values


def outlet_levels(m, cells, ch):
    """ADWR's fixed heads at the outlet vs measured rise of wells near it."""
    chd = m.chd.stress_period_data
    heads = []
    for p in range(R.LAST_MODEL_YEAR - am.FIRST_YEAR + 1):
        x = pd.DataFrame(chd[p])
        x = x[(x.k == 0) & x.set_index(["i", "j"]).index.isin([tuple(c) for c in cells])]
        heads.append({"year": am.FIRST_YEAR + p, "fixed_head_ft": x.shead.mean()})
    h = pd.DataFrame(heads).set_index("year")
    # well distance to the nearest outlet cell centre
    x = am.X0_FT + (cells[:, 1] + 0.5) * am.CELL_FT
    y = am.Y0_FT + (am.NROW - 1 - cells[:, 0] + 0.5) * am.CELL_FT
    tr = pyproj.Transformer.from_crs("EPSG:4326", am.UTM_FT, always_xy=True)
    wx, wy = tr.transform(ch.lon.values, ch.lat.values)
    mi = np.min(np.hypot(wx[:, None] - x[None], wy[:, None] - y[None]), axis=1) / 5280
    near = ch[mi <= OUTLET_MI]
    g = near.groupby("year")
    obs = pd.DataFrame({"median_rise_ft": g.rise_ft.median(), "n_wells": g.size()})
    out = h.join(obs, how="outer").loc[1985:YEARS[1]]
    return out, near.site.nunique()


def numbers_tex(bud, lev, n_wells) -> str:
    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    out = "% Written by pipeline/flow_budget_report.py. Do not edit.\n"
    for run, tag in (("base", "Base"), ("hold2010", "Hold")):
        b = bud[bud.run == run].set_index("year")
        for (y0, y1), per in (((2005, 2010), "Cal"), ((2011, 2024), "Test")):
            s = b.loc[y0:y1].mean(numeric_only=True)
            # all as positive amounts in the direction named
            for col, n, sign in (("recharge", "Recharge", 1), ("wells", "Pumping", -1),
                                 ("storage", "StorageGain", -1), ("net_out_to_rest", "ToRest", 1),
                                 ("net_out_to_urban", "FromUrban", -1),
                                 ("net_out_to_river", "FromRiver", -1),
                                 ("outlet_fixed_head", "Outlet", -1)):
                out += mac(f"Fb{tag}{per}{n}", f"{sign * s[col]:,.0f}")
        out += mac(f"Fb{tag}StorageGainTwentyEleven", f"{-b.loc[2011, 'storage']:,.0f}")
        out += mac(f"Fb{tag}StorageGainTwentyTwentyFour", f"{-b.loc[2024, 'storage']:,.0f}")
    lv = lev.copy()
    lv["obs_cum"] = lv.median_rise_ft.where(lv.n_wells >= MIN_OUTLET_WELLS).fillna(0).cumsum()
    out += mac("OutletWells", n_wells)
    out += mac("OutletHeadEightyFive", f"{lv.loc[1985, 'fixed_head_ft']:,.0f}")
    out += mac("OutletHeadTwentyTen", f"{lv.loc[2010, 'fixed_head_ft']:,.0f}")
    out += mac("OutletHeadRiseCal", f"{lv.loc[2010, 'fixed_head_ft'] - lv.loc[1985, 'fixed_head_ft']:+.0f}")
    out += mac("OutletObsRiseCal", f"{lv.loc[1986:2010, 'median_rise_ft'].where(lv.loc[1986:2010, 'n_wells'] >= MIN_OUTLET_WELLS).sum():+.0f}")
    out += mac("OutletObsRiseTest", f"{lv.loc[2011:2024, 'median_rise_ft'].where(lv.loc[2011:2024, 'n_wells'] >= MIN_OUTLET_WELLS).sum():+.0f}")
    out += mac("OutletObsYearsTest", int((lv.loc[2011:2024, "n_wells"] >= MIN_OUTLET_WELLS).sum()))
    return out


def figure(bud, lev, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    for run, ls in (("base", "-"), ("hold2010", (0, (4, 2)))):
        b = bud[bud.run == run].set_index("year")
        for col, c, lab in (("net_out_to_rest", "#257de0", "Net flow to the rest of the model"),
                            ("storage", "#f47230", "Storage gain")):
            # MODFLOW storage term is positive when water leaves storage
            v = -b[col] if col == "storage" else b[col]
            ax.plot(b.index, v / 1000, color=c, ls=ls, lw=1.8,
                    label=f"{lab} ({'test inputs' if run == 'base' else '2010 inputs held'})")
    ax.axvspan(2010.5, 2024.5, color="#ececec", lw=0, zorder=0)
    ax.set_ylabel("Thousand acre feet per year", fontsize=9)
    ax.set_title("Recharge zone in ADWR's model", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    lv = lev.loc[1985:]
    obs = lv.median_rise_ft.where(lv.n_wells >= MIN_OUTLET_WELLS).fillna(0).cumsum()
    ax.plot(lv.index, lv.fixed_head_ft.ffill() - lv.fixed_head_ft.loc[1985], color="#7a4fc9", lw=2,
            label="ADWR fixed head at the north outlet (held after 2010)")
    ax.plot(lv.index, obs, color="#191919", lw=2, label="Measured wells near the outlet")
    ax.axvspan(2010.5, 2024.5, color="#ececec", lw=0, zorder=0)
    ax.set_ylabel("Change since 1985 (ft)", fontsize=9)
    ax.set_title("North outlet toward Pinal County", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    for a in axes:
        a.grid(axis="y", color="#e0e0e0", lw=0.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def gravity_numbers() -> str:
    """Recharge zone storage change 2016 to 2021, gravity against ADWR's model."""
    g = pd.read_csv(GENERATED / "adwr_model_gravity.csv")
    g = g[(g.network == "tucson") & (g.zone == "recharge")]
    o, mo = g.mean_ft.sum(), g.model_ft.sum()
    return (f"\\newcommand{{\\FbGravObs}}{{{o:+.1f}}}\n"
            f"\\newcommand{{\\FbGravModel}}{{{mo:+.1f}}}\n"
            f"\\newcommand{{\\FbGravPct}}{{{100 * o / mo:.0f}}}\n")


def write_numbers():
    bud = pd.read_csv(GENERATED / "flow_budget.csv")
    lev = pd.read_csv(GENERATED / "outlet_levels.csv", index_col=0)
    n = int(open(GENERATED / "outlet_wells.txt").read())
    (GENERATED / "flow_budget_numbers.tex").write_text(numbers_tex(bud, lev, n) + gravity_numbers())


def main():
    import sys

    if "--numbers" in sys.argv:
        write_numbers()
        print((GENERATED / "flow_budget_numbers.tex").read_text())
        return
    src, m, zone, base, ti = amr.setup()
    ib = m.bas6.ibound.array
    outlet, cells = outlet_cells(m, zone)
    buds = []
    for kind in ("base", "hold2010"):
        tmp, ws = run(kind, src, base, ti)
        buds.append(zone_budget(ws, zone, ib, outlet).assign(run=kind))
        tmp.cleanup()
        print(kind, "done")
    bud = pd.concat(buds, ignore_index=True)
    ch, _ = dr.well_table()
    lev, n_wells = outlet_levels(m, cells, ch)
    bud.to_csv(GENERATED / "flow_budget.csv", index=False, float_format="%.0f")
    lev.to_csv(GENERATED / "outlet_levels.csv", float_format="%.2f")
    (GENERATED / "outlet_wells.txt").write_text(str(n_wells))
    write_numbers()
    figure(bud, lev, FIGURES / "flow_budget.pdf")
    pd.set_option("display.width", 250)
    print(bud.round(0).to_string())
    print(lev.round(1).to_string())
    print((GENERATED / "flow_budget_numbers.tex").read_text())


if __name__ == "__main__":
    main()
