"""Why the budget misses the urban zone in the benchmark against ADWR's model.

Run with  python -m pipeline.urban_diagnosis_report  (after benchmark_report).
A diagnosis after the benchmark, nothing refit, budget parameters unchanged.

1. Timing. Correlation of the urban zone's measured yearly change (the shared
   well series of the benchmark) with that year's and earlier years' channel
   recharge in the urban zone, in calibration and test years, and of the
   budget's error with channel recharge.
2. A diagnostic run of the tested budget with urban channel recharge in
   2011 to 2024 replaced by its 2011 to 2024 mean (same total, no year to year
   swings), scored on the shared series like the benchmark.
3. Bias. The mean yearly shortfall of the budget and of ADWR's model, and the
   water it stands for at the budget's urban specific yield and area.

Writes publication/generated/urban_diagnosis.csv and urban_diagnosis_numbers.tex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import budget as B, validation as V, validation_report as vr
from pipeline.paths import GENERATED


def shared_series() -> pd.DataFrame:
    a = pd.read_csv(GENERATED / "adwr_model_levels.csv")
    return a[a.zone == "urban"].set_index("year")[["observed_ft", "simulated_ft"]]


def budget_urban(b, inputs) -> pd.Series:
    run = V.simulate(b["s"], b["p"], inputs)
    eq = B.observed_equivalent(b["s"], run["dH"])
    return pd.Series(eq[:, B.ZONES.index("urban")], index=run["years"])


def scores(sim: pd.Series, obs: pd.Series) -> dict:
    y = obs.loc[V.TEST[0]:V.TEST[1]].index
    e = sim.loc[y].values - obs.loc[y].values
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "r": float(np.corrcoef(sim.loc[y], obs.loc[y])[0, 1]),
            "mean_error": float(e.mean()), "total": float(sim.loc[y].sum())}


def main():
    b, test_inputs, inputs, _ = vr.build()
    sh = shared_series()
    obs = sh.observed_ft

    chan = (inputs[(inputs.zone == "urban") & (inputs.term == "recharge_channel")]
            .groupby("year").af.sum())
    d = pd.DataFrame({"obs": obs, "ch0": chan, "ch1": chan.shift(1), "ch2": chan.shift(2)})
    corr = {}
    for per, (y0, y1) in (("Cal", (1986, 2010)), ("Test", V.TEST)):
        x = d.loc[y0:y1].dropna()
        for lag in ("ch0", "ch1", "ch2"):
            corr[f"{per}{lag}"] = x.obs.corr(x[lag])

    tested = budget_urban(b, inputs)
    flat = inputs.copy()
    m = (flat.zone == "urban") & (flat.term == "recharge_channel") & flat.year.between(*V.TEST)
    flat.loc[m, "af"] = flat.loc[m].groupby("year").af.sum().mean() / m.groupby(flat.year).sum()[
        flat.loc[m, "year"]].values
    smooth = budget_urban(b, flat)
    assert np.isclose(flat.loc[m, "af"].sum(), inputs.loc[m, "af"].sum())

    adwr = sh.simulated_ft
    rows = {"tested budget": scores(tested, obs), "budget, flat urban channel recharge":
            scores(smooth, obs), "ADWR model": scores(adwr, obs)}
    t = pd.DataFrame(rows).T
    y = obs.loc[V.TEST[0]:V.TEST[1]].index
    err_corr = (tested.loc[y] - obs.loc[y]).corr(chan.loc[y])
    t.to_csv(GENERATED / "urban_diagnosis.csv", float_format="%.3f")

    params = {x["name"]: x["value"] for x in
              __import__("json").loads((GENERATED / "budget_params.json").read_text())["parameters"]}
    area = __import__("json").loads((GENERATED / "budget_params.json").read_text())["area_acres"]["urban"]
    sy = params["sy_urban"]

    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    out = "% Written by pipeline/urban_diagnosis_report.py. Do not edit.\n"
    for k, v in corr.items():
        lag = {"ch0": "Same", "ch1": "LagOne", "ch2": "LagTwo"}[k[-3:]]
        out += mac(f"Urb{k[:-3]}Corr{lag}", f"{v:+.2f}")
    out += mac("UrbErrCorrChannel", f"{err_corr:+.2f}")
    for key, tag in (("tested budget", "Tested"), ("budget, flat urban channel recharge", "Flat"),
                     ("ADWR model", "Adwr")):
        r = t.loc[key]
        out += mac(f"Urb{tag}Rmse", f"{r.rmse:.2f}")
        out += mac(f"Urb{tag}R", f"{r.r:+.2f}")
        out += mac(f"Urb{tag}Bias", f"{r.mean_error:+.2f}")
        out += mac(f"Urb{tag}Total", f"{r.total:+.1f}")
    out += mac("UrbObsTotal", f"{obs.loc[y].sum():+.1f}")
    out += mac("UrbFlatRatio", f"{100 * (t.loc['budget, flat urban channel recharge', 'rmse'] / t.loc['ADWR model', 'rmse'] - 1):+.0f}")
    out += mac("UrbSy", f"{sy:.2f}")
    out += mac("UrbArea", f"{area:,.0f}")
    out += mac("UrbBiasAf", f"{round(-t.loc['tested budget', 'mean_error'] * sy * area, -2):,.0f}")
    out += mac("UrbChannelMin", f"{chan.loc[y].min():,.0f}")
    out += mac("UrbChannelMax", f"{chan.loc[y].max():,.0f}")
    out += mac("UrbChannelMean", f"{chan.loc[y].mean():,.0f}")
    (GENERATED / "urban_diagnosis_numbers.tex").write_text(out)
    print(t.round(3).to_string())
    print(out)


if __name__ == "__main__":
    main()
