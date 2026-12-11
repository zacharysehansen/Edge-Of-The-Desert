"""The town's desert mammal index for the engine (methodology, "Desert mammals, fixed before building").

Writes engine/mammals_data.json from Burnett (2025) Table S4 and the greenness
inputs, then publication/generated/mammals_numbers.tex and
publication/figures/mammals.pdf (the index from Tucson's measured impervious
share, 1985 to 2024, and business as usual and two scenarios to 2100).

    python -m pipeline.mammals_report
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.paths import FIGURES, GENERATED, ROOT

ENGINE_DATA = ROOT / "engine" / "mammals_data.json"
CITY_YEAR = ROOT / "data" / "raw" / "v5" / "greenness" / "city_year.csv"
# Burnett (2025), chapter 2, Appendix B, Table S4 (top model of native mammal richness) and Results
COEF = {"intercept": 6.78, "effort": 0.004, "impervious": -0.07, "mean_effort_nights": 484.77}
# acres paved per person, the population scenarios' tokens (engine/scenarios.json, P-1 and P-2)
PAVED = {"suburb": 0.35 / 7.5, "core": 0.70 / 37.5}


def main() -> None:
    green = json.loads((ROOT / "engine" / "greenness_data.json").read_text())
    dem = json.loads((ROOT / "engine" / "demand_data.json").read_text())
    data = {"_doc": "Desert mammal index inputs (pipeline/mammals_report.py). Declared, not fitted.",
            "coef": COEF, "impervious0": green["base_inputs"]["impervious"],
            "urban_area_acres": green["urban_area_acres"], "population0": dem["population0"],
            "mix": dem["mix"], "paved_per_person": PAVED}
    ENGINE_DATA.write_text(json.dumps(data, indent=1) + "\n")
    from engine import groundwater, mammals
    mammals.load.cache_clear()

    cy = pd.read_csv(CITY_YEAR)
    t = cy[cy.city == "Tucson"].set_index("year").impervious
    hist = pd.Series({y: mammals.index_at(v) for y, v in t.items()})

    runs = {c: groundwater.run([c] if c else [], "middle", False) for c in ("", "P-1", "P-2", "P-5", "E-4")}
    years = np.array(runs[""]["years"])
    m = {c: np.array(r["outputs"]["mammals"]["scenario"]) for c, r in runs.items()}

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(hist.index, hist.values, color="#374151", lw=1.6, label="from measured paving")
    for c, col in (("", "#6b7280"), ("P-1", "#b91c1c"), ("P-2", "#c2410c"), ("P-5", "#15803d")):
        ax.plot(years, m[c], color=col, lw=1.3, ls="-" if c else "--", label=c or "business as usual")
    ax.axhline(100, color="#9ca3af", lw=0.6, ls=":")
    ax.set_ylabel("Desert mammal index (2020 to 2024 = 100)")
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "mammals.pdf")
    plt.close(fig)

    def mac(n, v):
        return f"\\newcommand{{\\Mammal{n}}}{{{v}}}\n"

    o = "% Written by pipeline/mammals_report.py. Do not edit.\n"
    o += mac("SpeciesZero", f"{mammals.species(data['impervious0']):.2f}")
    o += mac("ImpZero", f"{data['impervious0']:.1f}") + mac("AcresUA", f"{data['urban_area_acres']:,.0f}")
    o += mac("PerPoint", f"{100 * -COEF['impervious'] / mammals.species(data['impervious0']):.1f}")
    o += mac("ImpFirst", f"{t.iloc[0]:.1f}") + mac("YearFirst", int(t.index[0]))
    o += mac("IdxFirst", f"{hist.iloc[0]:.1f}") + mac("IdxSixteen", f"{hist.loc[2016]:.1f}")
    o += mac("IdxTwentyFour", f"{hist.loc[2024]:.1f}")
    i50 = int(np.where(years == 2050)[0][0])
    o += mac("BauFifty", f"{m[''][i50]:.1f}") + mac("BauEnd", f"{m[''][-1]:.1f}")
    for c, w in (("P-1", "Sprawl"), ("P-2", "Compact"), ("P-5", "NoGrowth"), ("E-4", "Industry")):
        o += mac(f"{w}End", f"{m[c][-1]:.1f}") + mac(f"{w}Diff", f"{m[c][-1] - m[''][-1]:+.1f}".replace("-", "$-$"))
    (GENERATED / "mammals_numbers.tex").write_text(o)
    print(o)


if __name__ == "__main__":
    main()
