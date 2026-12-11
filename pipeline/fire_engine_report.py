"""The town's wildfire inputs for the engine, from the frozen cell model (results, sec:firetown).

Reads the frozen model (engine/fire_cells_model.json, pipeline/fire_final_check.py)
and Tucson's 2 km cells, writes engine/fire_data.json and
publication/generated/firetown_numbers.tex, and publication/figures/wildfire_town.pdf.

    python -m pipeline.fire_engine_report
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline import fire_dev_model as M
from pipeline import fire_report as FR
from pipeline.paths import FIGURES, GENERATED, ROOT

ENGINE_DATA = ROOT / "engine" / "fire_data.json"
MODEL = ROOT / "engine" / "fire_cells_model.json"
BASE = (2020, 2024)


def main() -> None:
    m = json.loads(MODEL.read_text())
    p = M.panel()
    t = p[p.city == "Tucson"]
    c = t[t.year == 2020].sort_values(["ix", "iy"])
    clim = pd.read_csv(M.D.DEV / "climate.csv")
    tc = clim[clim.city == "Tucson"].set_index("year")
    rain_mean = float(tc.winter_pr.mean())
    rain0 = float(tc.winter_pr.loc[BASE[0]:BASE[1]].mean())
    fires0 = float(t[t.year.between(*BASE)].groupby("year").fires.sum().mean())
    dem = json.loads((ROOT / "engine" / "demand_data.json").read_text())
    data = {
        "_doc": "Wildfire in the town (pipeline/fire_engine_report.py, results 'Wildfire in the town'). Expected fires "
                "of at least 10 acres a year in Tucson's fire area = fires0 * (1 + shrink * (model / model0 - 1)), "
                "the model summed over Tucson's 2 km cells.",
        "fires0": fires0, "shrink": m["shrink"], "rates": m["rates"], "rain": m["rain"], "beta": m["beta"],
        "rain_mean_mm": rain_mean, "rain0_mm": rain0, "suburb0": dem["population0"] * dem["mix"]["suburb"],
        "buffel": {"km2_2018": FR.BUFFEL_2018, "rate": FR.buffel_rate(), "start": FR.BUFFEL_START,
                   "hold_after": FR.BUFFEL_START + FR.BUFFEL_YEARS, "land_year": 2019},
        "cells": {"km2": c.km2.round(5).tolist(), "wui": c.wui.round(2).tolist(), "other": c.other.round(2).tolist(),
                  **{k: c[k].round(5).tolist() for k in M.LAND}},
    }
    ENGINE_DATA.write_text(json.dumps(data) + "\n")

    from engine import fire
    fire.load.cache_clear()
    fire._model0.cache_clear()
    # Tucson's own years, computed the same way, set the classes
    hist = []
    wui_hist = t.groupby("year").wui.sum()
    for y in range(1992, 2025):
        x = fire.inputs_for(y, wui_scale=float(wui_hist.loc[y] / wui_hist.loc[2020]),
                            rain_mm=float(tc.winter_pr.loc[y]))
        hist.append({"year": y, "expected": fire.expected_from(x),
                     "fires": float(t[t.year == y].fires.sum())})
    hist = pd.DataFrame(hist)
    cuts = [float(v) for v in np.quantile(hist.expected, [1 / 3, 2 / 3])]
    data["cuts"] = cuts
    ENGINE_DATA.write_text(json.dumps(data) + "\n")
    fire.load.cache_clear()
    fire._model0.cache_clear()

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(hist.year, hist.fires, color="#d1d5db", width=0.8, label="counted")
    ax.plot(hist.year, hist.expected, color="#c2410c", lw=1.6, label="expected")
    for v in cuts:
        ax.axhline(v, color="#6b7280", lw=0.7, ls=":")
    ax.set_ylabel("Tucson fires of 10 acres or more")
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIGURES / "wildfire_town.pdf")
    plt.close(fig)

    def mac(n, v):
        return f"\\newcommand{{\\FireTown{n}}}{{{v}}}\n"

    o = "% Written by pipeline/fire_engine_report.py. Do not edit.\n"
    o += mac("Cells", len(c)) + mac("FiresZero", f"{fires0:.1f}")
    o += mac("CutLow", f"{cuts[0]:.1f}") + mac("CutHigh", f"{cuts[1]:.1f}")
    o += mac("ExpMin", f"{hist.expected.min():.1f}") + mac("ExpMax", f"{hist.expected.max():.1f}")
    b48 = fire.expected_from(fire.inputs_for(2048)) / fire.expected_from(fire.inputs_for(2022)) - 1
    o += mac("BuffelPct", f"{100 * b48:.1f}")
    from engine import groundwater
    words = {"dry": "Dry", "middle": "Middle", "wet": "Wet"}
    for fut, w in words.items():
        r = groundwater.run(["P-1"], fut, False)["outputs"]["wildfire"]
        eb, e, cls = np.array(r["expected_bau"]), np.array(r["expected"]), np.array(r["bau"])
        o += mac(f"Early{w}", f"{eb[:25].mean():.1f}") + mac(f"Late{w}", f"{eb[-25:].mean():.1f}")
        o += mac(f"High{w}", f"{100 * (cls == 3).mean():.0f}") + mac(f"Low{w}", f"{100 * (cls == 1).mean():.0f}")
        o += mac(f"Sprawl{w}", f"{e[-1] - eb[-1]:.2f}")
        o += mac(f"SprawlYears{w}", int((np.array(r["scenario"]) != cls).sum()))
    (GENERATED / "firetown_numbers.tex").write_text(o)
    print(hist.to_string(), cuts, "buffel 2048 vs 2022", b48)


if __name__ == "__main__":
    main()
