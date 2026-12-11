"""Wildfire final check on the sealed cities (results, sec:firefrozen and sec:firecities).

Fits the frozen model (fire_dev_model.fit_additive2 with slopes log_wui and
log_other, winter rain on fine fuel land and on other land) on the five design
and four development cities, reads the sealed cities' fires for the first
time, and scores them: yearly change in fire rate against no change pooled
over the four, and the 1992 to 2024 fires per cell against spreading them
evenly by area in at least three of the four. Prediction mixes the spread
half and half with even and halves the yearly change (MIX, SHRINK).
Writes publication/generated/firefinal_numbers.tex and firefinal_check.csv.

    python -m pipeline.fire_final_check
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import fire_dev_data as D
from pipeline import fire_dev_model as M
from pipeline import fire_report as FR
from pipeline.paths import GENERATED, ROOT

SLOPES = ["log_wui", "log_other"]
MIX, SHRINK = 0.5, 0.5
MODEL_OUT = ROOT / "engine" / "fire_cells_model.json"


def short(c: str) -> str:
    return c.split(",")[0].split("--")[0]


def main() -> None:
    train = M.panel()
    m = M.fit_additive2(train, SLOPES)
    sealed_fires = D.DEV / "fires_sealed.csv"
    if not sealed_fires.exists():
        D.fires(sealed=True)
    p = M.panel("fires_sealed.csv", groups=("sealed",))
    store = {}
    for c in sorted(p.city.unique()):
        g = p[p.city == c]
        store[c] = g[["ix", "iy", "year", "km2", "fires"]].assign(mu=M.predict_additive2(g, m))
    r = M.evaluate(store, MIX, SHRINK)
    pooled_m = float(np.sqrt(r.sq_model.sum() / r.n.sum()))
    pooled_n = float(np.sqrt(r.sq_nochange.sum() / r.n.sum()))
    yearly_ok = pooled_m < pooled_n
    spatial_n = int(r.spatial_beats.sum())
    directions = m["beta"]["log_wui"] > 0 and m["rain"]["fine"] > 0
    passes = yearly_ok and spatial_n >= 3 and directions
    r.to_csv(GENERATED / "firefinal_check.csv", index=False)
    MODEL_OUT.write_text(json.dumps({
        "_doc": "Frozen wildfire cell model fitted on design and development cities (pipeline/fire_final_check.py).",
        "beta": m["beta"], "se": m["se"], "rain": m["rain"], "rates": m["rates"], "alpha": m["alpha"],
        "const": m["const"], "mix": MIX, "shrink": SHRINK}) + "\n")

    def mac(n, v):
        return f"\\newcommand{{\\FireFinal{n}}}{{{v}}}\n"

    o = "% Written by pipeline/fire_final_check.py. Do not edit.\n"
    o += mac("Passes", "passes" if passes else "fails")
    o += mac("PooledModel", f"{pooled_m:.2f}") + mac("PooledNoChange", f"{pooled_n:.2f}")
    o += mac("SpatialBeaten", spatial_n) + mac("Fires", int(r.fires.sum()))
    o += mac("Wui", f"{m['beta']['log_wui']:.3f}") + mac("WuiSe", f"{m['se']['log_wui']:.3f}")
    o += mac("Other", f"{m['beta']['log_other']:.3f}") + mac("OtherSe", f"{m['se']['log_other']:.3f}")
    o += mac("RainFine", f"{m['rain']['fine']:.2f}") + mac("RainFineSe", f"{m['se']['rain_fine']:.2f}")
    o += mac("RainOther", f"{m['rain']['other']:.2f}") + mac("RainOtherSe", f"{m['se']['rain_other']:.2f}")
    o += mac("Alpha", f"{m['alpha']:.1f}")
    for k, v in m["rates"].items():
        o += mac("Rate" + k.replace("_", " ").title().replace(" ", ""), f"{v:.2f}")
    words = {0: "One", 1: "Two", 2: "Three", 3: "Four"}
    for i, x in r.reset_index(drop=True).iterrows():
        w = words[i]
        o += mac(f"City{w}", short(x.city)) + mac(f"City{w}Fires", int(x.fires))
        o += mac(f"City{w}Model", f"{x.rmse_model:.2f}") + mac(f"City{w}NoChange", f"{x.rmse_no_change:.2f}" if "rmse_no_change" in x else f"{x.rmse_nochange:.2f}")
        o += mac(f"City{w}Dev", f"{x.dev_model:.1f}") + mac(f"City{w}DevEven", f"{x.dev_even:.1f}")
    (GENERATED / "firefinal_numbers.tex").write_text(o)
    print(r.round(3).to_string())
    print("pooled", round(pooled_m, 3), "vs", round(pooled_n, 3), "spatial", spatial_n, "directions", directions,
          "PASSES" if passes else "FAILS")


if __name__ == "__main__":
    main()
