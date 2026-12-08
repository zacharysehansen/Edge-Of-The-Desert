"""Ticket 09 outputs: the six climate settings for the exhibit.

Run with  python -m pipeline.climate_futures_report
(after pipeline.loca2 and climate_report). Rules fixed in the methodology
("How the climate futures are built", commit c26c410) before any LOCA2 data
was downloaded; see pipeline/climate_futures.py.

Writes into publication/generated: climate_futures.csv (future, drought,
run, zone, model year 2026 to 2100, winter and summer precipitation and
temperatures), climate_futures_ranking.csv, climate_futures_correction.csv,
climate_futures_runs.csv and climate_futures_numbers.tex, and
publication/figures/climate_futures.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import climate as c, climate_futures as cf, loca2  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
COLORS = {"dry": "#f47230", "middle": "#191919", "wet": "#257de0"}
REPLAY_YEARS = 10


def _to_physical(df: pd.DataFrame, var: str) -> pd.Series:
    u = str(df.units.iloc[0]).replace(" ", "")
    if var == "pr":
        if u in ("kgm-2s-1", "kg/m2/s", "kgm-2s-1."):
            return df.value * 86400 * df.days
        if u in ("mm/day", "mmd-1", "mm/d"):
            return df.value * df.days
        raise ValueError(f"unknown precipitation units {u!r}")
    if u == "K":
        return df.value - 273.15
    if u in ("C", "degC", "°C"):
        return df.value
    raise ValueError(f"unknown temperature units {u!r}")


def load_runs() -> pd.DataFrame:
    r = loca2.runs()
    r = r[r.member.notna()]
    seasonal = []
    for model, member in zip(r.model, r.member):
        parts = {}
        for var in loca2.VARS:
            d = pd.concat([pd.read_csv(loca2.OUT / f"{model}.{member}.{e}.{var}.csv")
                           for e in loca2.EXPERIMENTS])
            d = d.drop_duplicates(["year", "month", "zone"])
            d[var] = _to_physical(d, var)
            parts[var] = d.set_index(["zone", "year", "month"])[var]
        m = pd.concat(parts, axis=1).reset_index()
        m = m.rename(columns={"pr": "ppt", "tasmax": "tmax"})
        m["tmean"] = (m.tmax + m.tasmin) / 2
        s = c.seasonal(m.drop(columns="tasmin").assign(run=f"{model}.{member}"), by=("run", "zone"))
        seasonal.append(s)
    return pd.concat(seasonal, ignore_index=True)


def area() -> dict:
    g = json.loads(loca2.ZONES_FILE.read_text())
    return {f["properties"]["zone"]: f["properties"]["area_km2"] for f in g["features"]}


def build():
    prism = pd.read_csv(GENERATED / "climate_seasonal_by_zone.csv")
    raw = load_runs()
    corr, factors = cf.correct(raw, prism)
    ranking = cf.rank(corr, area())
    window = c.driest_window(prism, REPLAY_YEARS)[:2]
    dry = cf.drought(corr, prism, window)
    keep = ranking[ranking.future != ""][["run", "future", "representative"]]
    rows = []
    for tag, d in (("off", corr), ("on", dry)):
        x = d[d.model_year.between(*cf.FUTURE_YEARS)].merge(keep, on="run")
        rows.append(x.assign(drought=tag))
    futures = pd.concat(rows, ignore_index=True)
    return prism, raw, corr, factors, ranking, futures, window


def numbers_tex(prism, raw, corr, factors, ranking, futures, window) -> str:
    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    a = pd.Series(area())
    wmean = lambda s: float((s * a[s.index]).sum() / a[s.index].sum())  # noqa: E731
    base_p = prism[prism.model_year.between(*cf.BASELINE)].assign(
        p=lambda d: d.winter_ppt + d.summer_ppt).groupby("zone").p.mean()
    base_t = prism[prism.model_year.between(*cf.BASELINE)].groupby("zone").summer_tmax.mean()
    out = "% Written by pipeline/climate_futures_report.py. Do not edit.\n"
    out += mac("FutRuns", raw.run.nunique())
    out += mac("FutBasePpt", f"{wmean(base_p):.0f}")
    lr = ranking.set_index("run")
    for f in cf.PERCENTILES:
        t = f.capitalize()
        rep = ranking[(ranking.future == f) & ranking.representative].iloc[0]
        out += mac(f"Fut{t}Run", rep.run.split(".")[0])
        out += mac(f"Fut{t}Ppt", f"{rep.ppt_2050_2100:.0f}")
        out += mac(f"Fut{t}PptPct", f"{100 * (rep.ppt_2050_2100 / wmean(base_p) - 1):+.0f}")
        members = ranking[ranking.future == f]
        out += mac(f"Fut{t}PptLow", f"{100 * (members.ppt_2050_2100.min() / wmean(base_p) - 1):+.0f}")
        out += mac(f"Fut{t}PptHigh", f"{100 * (members.ppt_2050_2100.max() / wmean(base_p) - 1):+.0f}")
        x = corr[(corr.run == rep.run) & corr.model_year.between(*cf.RANK_YEARS)]
        dt = x.groupby("zone").summer_tmax.mean() - base_t
        out += mac(f"Fut{t}SummerTmaxRise", f"{wmean(dt):.1f}")
    allp = ranking.ppt_2050_2100
    out += mac("FutAllPptLow", f"{100 * (allp.min() / wmean(base_p) - 1):+.0f}")
    out += mac("FutAllPptHigh", f"{100 * (allp.max() / wmean(base_p) - 1):+.0f}")
    out += mac("FutAllPptWetter", int((allp > wmean(base_p)).sum()))
    x = corr[corr.model_year.between(*cf.RANK_YEARS)].groupby(["run", "zone"]).summer_tmax.mean()
    dt = (x.unstack() - base_t).apply(wmean, axis=1)
    out += mac("FutAllTmaxRiseLow", f"{dt.min():.1f}")
    out += mac("FutAllTmaxRiseHigh", f"{dt.max():.1f}")
    for v, t in (("winter_ppt_ratio", "WinterRatio"), ("summer_ppt_ratio", "SummerRatio")):
        out += mac(f"Fut{t}Low", f"{factors[v].min():.2f}")
        out += mac(f"Fut{t}High", f"{factors[v].max():.2f}")
    sh = factors[[c_ for c_ in factors.columns if c_.endswith("_shift")]].stack()
    out += mac("FutShiftLow", f"{sh.min():+.1f}")
    out += mac("FutShiftHigh", f"{sh.max():+.1f}")
    # check outside the correction years: 2015 to 2024, observed against the runs
    ck = (2015, 2024)
    po = prism[prism.model_year.between(*ck)]
    ro = corr[corr.model_year.between(*ck)]
    obs_p = wmean(po.assign(p=po.winter_ppt + po.summer_ppt).groupby("zone").p.mean())
    obs_t = wmean(po.groupby("zone").summer_tmax.mean())
    run_p = ro.assign(p=ro.winter_ppt + ro.summer_ppt).groupby(["run", "zone"]).p.mean().unstack()
    run_t = ro.groupby(["run", "zone"]).summer_tmax.mean().unstack()
    run_p, run_t = run_p.apply(wmean, axis=1), run_t.apply(wmean, axis=1)
    out += mac("FutCheckObsPpt", f"{obs_p:.0f}")
    out += mac("FutCheckRunPptMedian", f"{run_p.median():.0f}")
    out += mac("FutCheckRunPptLow", f"{run_p.min():.0f}")
    out += mac("FutCheckRunPptHigh", f"{run_p.max():.0f}")
    out += mac("FutCheckObsTmax", f"{obs_t:.1f}")
    out += mac("FutCheckRunTmaxMedian", f"{run_t.median():.1f}")
    out += mac("FutCheckRunTmaxLow", f"{run_t.min():.1f}")
    out += mac("FutCheckRunTmaxHigh", f"{run_t.max():.1f}")
    out += mac("FutCheckTmaxBelow", int((run_t < obs_t).sum()))
    on = futures[(futures.drought == "on") & futures.model_year.between(*cf.DROUGHT_YEARS)]
    off = futures[(futures.drought == "off") & futures.model_year.between(*cf.FUTURE_YEARS)]
    pon = (on.winter_ppt + on.summer_ppt).mean()
    poff = (off.winter_ppt + off.summer_ppt).mean()
    out += mac("FutDroughtPct", f"{100 * pon / poff:.0f}")
    out += mac("FutDroughtStart", cf.DROUGHT_YEARS[0])
    out += mac("FutDroughtEnd", cf.DROUGHT_YEARS[1])
    out += mac("FutReplayStart", window[0])
    out += mac("FutReplayEnd", window[1])
    return out


def figure(prism, corr, ranking, futures, path):
    a = pd.Series(area())

    def zmean(d, col):
        g = d.groupby(["run", "model_year", "zone"])[col].mean().unstack()
        return (g * a[g.columns]).sum(axis=1) / a[g.columns].sum()

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)
    hist = prism.assign(p=prism.winter_ppt + prism.summer_ppt)
    hp = (hist.groupby(["model_year", "zone"]).p.mean().unstack() * a).sum(axis=1) / a.sum()
    ht = (hist.groupby(["model_year", "zone"]).summer_tmax.mean().unstack() * a).sum(axis=1) / a.sum()
    axes[0].plot(hp.index, hp.rolling(11, center=True).mean(), color=TEXT2, lw=1.2,
                 label="PRISM, observed")
    axes[1].plot(ht.index, ht.rolling(11, center=True).mean(), color=TEXT2, lw=1.2)
    for f, col in COLORS.items():
        members = ranking[ranking.future == f].run
        d = corr[corr.run.isin(members) & (corr.model_year >= cf.BASELINE[0])]
        p = zmean(d.assign(p=d.winter_ppt + d.summer_ppt), "p").unstack(0)
        t = zmean(d, "summer_tmax").unstack(0)
        rep = ranking[(ranking.future == f) & ranking.representative].run.iloc[0]
        for ax, s in ((axes[0], p), (axes[1], t)):
            sm = s.rolling(11, center=True).mean()
            ax.fill_between(sm.index, sm.min(axis=1), sm.max(axis=1), color=col, alpha=0.15, lw=0)
            ax.plot(sm.index, sm[rep], color=col, lw=1.5,
                    label=f"{f} ({rep.split('.')[0]})" if ax is axes[0] else None)
        don = futures[(futures.future == f) & (futures.drought == "on") & (futures.run == rep)]
        hon = d[(d.run == rep) & (d.model_year < cf.FUTURE_YEARS[0])]
        don = pd.concat([hon, don[hon.columns.intersection(don.columns)]])
        dp = zmean(don.assign(p=don.winter_ppt + don.summer_ppt), "p").droplevel(0)
        dp = dp.rolling(11, center=True).mean()
        axes[0].plot(dp.loc[cf.DROUGHT_YEARS[0] - 6:cf.DROUGHT_YEARS[1] + 6].index,
                     dp.loc[cf.DROUGHT_YEARS[0] - 6:cf.DROUGHT_YEARS[1] + 6], color=col, lw=1.0,
                     ls="--", label="with drought switch" if f == "middle" else None)
    axes[0].axvspan(*cf.DROUGHT_YEARS, color="#999999", alpha=0.12, lw=0)
    axes[0].text(cf.DROUGHT_YEARS[0], axes[0].get_ylim()[1], " drought switch", va="top",
                 fontsize=8, color=TEXT2)
    axes[0].set_ylabel("Precipitation, mm a year\n(11 year mean)", color=TEXT)
    axes[1].set_ylabel("Summer daily high, °C\n(11 year mean)", color=TEXT)
    axes[1].set_xlabel("Model year", color=TEXT)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    fig.tight_layout()
    fig.savefig(path)


def main():
    prism, raw, corr, factors, ranking, futures, window = build()
    cols = ["future", "drought", "run", "representative", "zone", "model_year",
            *cf.PPT, *cf.TEMP]
    futures[cols].sort_values(cols[:6]).to_csv(GENERATED / "climate_futures.csv", index=False,
                                               float_format="%.2f")
    ranking.to_csv(GENERATED / "climate_futures_ranking.csv", index=False, float_format="%.2f")
    factors.to_csv(GENERATED / "climate_futures_correction.csv", index=False, float_format="%.4f")
    corr[corr.model_year >= cf.BASELINE[0]].to_csv(GENERATED / "climate_futures_runs.csv",
                                                    index=False, float_format="%.2f")
    tex = numbers_tex(prism, raw, corr, factors, ranking, futures, window)
    (GENERATED / "climate_futures_numbers.tex").write_text(tex)
    figure(prism, corr, ranking, futures, FIGURES / "climate_futures.pdf")
    pd.set_option("display.width", 200)
    print(ranking.to_string())
    print(tex)


if __name__ == "__main__":
    main()
