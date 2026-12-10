"""River and native fish (ticket 16): the Living River check and what the engine runs from.

Rules are in the methodology ("River and native fish, fixed before building").
Writes engine/river_data.json, publication/generated/river_numbers.tex,
river_check.csv, river_permanence.csv and publication/figures/river.pdf.

    python -m pipeline.river_report
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline import river_data as R
from pipeline.paths import FIGURES, GENERATED, ROOT

ENGINE_DATA = ROOT / "engine" / "river_data.json"
PARAMS = GENERATED / "budget_params_revised7.json"
BASE_YEARS = (2020, 2024)
WET, DRY = 0.95, 0.60


def condition(share: float) -> str:
    """Leenhouts et al. (2006) flow permanence column."""
    return "wet" if share > WET else ("dry" if share < DRY else "intermediate")


def base(lr: pd.DataFrame) -> dict:
    out = {}
    for reach, g in lr.groupby("reach"):
        b = g[g.year.between(*BASE_YEARS)]
        out[reach] = {"miles0": float(b.june_miles.mean()), "release0_af": float(b.release_af.mean()),
                      "length_miles": R.REACH_MILES[reach]}
    return out


def miles(reach: dict, release_af: float) -> float:
    return min(reach["length_miles"], reach["miles0"] * release_af / reach["release0_af"])


def check(lr: pd.DataFrame, b: dict) -> pd.DataFrame:
    r = lr.copy()
    r["model_miles"] = [miles(b[x.reach], x.release_af) for x in r.itertuples()]
    return r


def figure(c: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), gridspec_kw={"width_ratios": [12, 5]})
    for ax, reach, title in zip(axes, ("northwest", "heritage"), ("Northwest reach", "Heritage reach")):
        g = c[c.reach == reach]
        ax.plot(g.year, g.june_miles, color="#1d4ed8", lw=1.6, marker="o", ms=3, label="Living River")
        ax.plot(g.year, g.model_miles, color="#c2410c", lw=1.2, ls="--", marker="s", ms=3, label="from release")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, None)
        ax.grid(axis="y", color="#e0e0e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("miles flowing in June")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "river.pdf")
    plt.close(fig)


def main() -> None:
    lr = R.living_river()
    b = base(lr)
    c = check(lr, b)
    perm = R.permanence()
    p0 = perm[perm.water_year.between(*BASE_YEARS)].groupby("gage").share.mean()
    rest = {reach: condition(min(p0[g] for g in gages)) for reach, gages in R.REACH_GAGES.items()}
    eff = json.loads(PARAMS.read_text())["effluent_reach"]
    assert eff["form"] == "cortaro"
    data = {
        "_doc": "River and fish (pipeline/river_report.py). Miles flowing in mid June per reach; releases in acre feet a year.",
        "reaches": b, "rest_class": rest, "recharge_per_af_cortaro": eff["coef"][1],
        "w2_release_af": R.W2_GPM * R.AF_PER_GPM_YEAR,
    }
    ENGINE_DATA.write_text(json.dumps(data, indent=1) + "\n")
    c.to_csv(GENERATED / "river_check.csv", index=False)
    perm.to_csv(GENERATED / "river_permanence.csv", index=False)
    figure(c)

    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))

    def mac(n, v):
        return f"\\newcommand{{\\Riv{n}}}{{{v}}}\n"

    o = "% Written by pipeline/river_report.py. Do not edit.\n"
    for reach, k in (("northwest", "Nw"), ("heritage", "Her")):
        g = c[c.reach == reach].sort_values("year")
        o += mac(f"{k}Miles", f"{b[reach]['miles0']:.1f}" if reach == "northwest" else f"{b[reach]['miles0']:.2f}")
        o += mac(f"{k}Release", f"{b[reach]['release0_af']:,.0f}")
        o += mac(f"{k}Rmse", f"{rmse(g.model_miles - g.june_miles):.1f}" if reach == "northwest"
                 else f"{rmse(g.model_miles - g.june_miles):.2f}")
        o += mac(f"{k}Persist", f"{rmse(g.june_miles.diff().dropna()):.1f}" if reach == "northwest"
                 else f"{rmse(g.june_miles.diff().dropna()):.2f}")
        o += mac(f"{k}Min", f"{g.june_miles.min():.1f}" if reach == "northwest" else f"{g.june_miles.min():.2f}")
        o += mac(f"{k}MinYear", int(g.loc[g.june_miles.idxmin(), "year"]))
    o += mac("NwFrom", min(R.NW_JUNE_MILES)) + mac("HerFrom", min(R.HERITAGE_JUNE_MILES))
    pv = perm.pivot(index="water_year", columns="gage", values="share")
    for gage, k in (("Congress Street", "Congress"), ("Cortaro", "Cortaro"), ("Trico Road", "Trico")):
        o += mac(f"Perm{k}Min", f"{100 * pv[gage].min():.0f}") + mac(f"Perm{k}Max", f"{100 * pv[gage].max():.0f}")
        o += mac(f"Perm{k}Base", f"{100 * p0[gage]:.0f}")
    o += mac("RestNw", rest["northwest"]) + mac("RestHer", rest["heritage"])
    o += mac("WTwoAf", f"{data['w2_release_af']:,.0f}") + mac("WTwoGpm", f"{R.W2_GPM:,}")
    o += mac("RechargeCoef", f"{eff['coef'][1]:.2f}")
    nw = c[c.reach == "northwest"].set_index("year")
    o += mac("FishNwFlowing", "yes" if (nw.loc[2017:, "june_miles"] > 0).all() else "no")
    her = c[c.reach == "heritage"].set_index("year")
    o += mac("FishHerFlowing", "yes" if (her.loc[2020:, "june_miles"] > 0).all() else "no")
    (GENERATED / "river_numbers.tex").write_text(o)
    print(c.to_string())
    print(pv.round(3).to_string())
    print(o)


if __name__ == "__main__":
    main()
