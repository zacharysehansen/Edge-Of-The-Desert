"""Results of the ensemble and headlines (ticket 19), from the stored runs.

    python -m pipeline.ensemble_params      # bootstrap parameter sets
    python -m engine.ensemble               # compute, check and store the 1,296 runs
    python -m pipeline.expectations_report --ensemble
    python -m pipeline.ensemble_report      # this: numbers, table and figure

Writes publication/generated/ensemble_numbers.tex, ensemble_helps.csv,
ensemble_helps_table.tex and publication/figures/ensemble_lines.pdf.
"""

from __future__ import annotations

import csv
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from engine import ensemble as E
from pipeline.paths import GENERATED

FIGURES = GENERATED.parent / "figures"
OUTS = ("urban_groundwater", "recharge_groundwater", "greenness", "river", "fish", "birds", "wildfire", "mammals")
SHORT = {"urban_groundwater": "City", "recharge_groundwater": "Avra", "greenness": "Green", "river": "River",
         "fish": "Fish", "birds": "Birds", "wildfire": "Fire", "mammals": "Mammals"}
WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def growth_acres() -> float:
    """Land business as usual's growth is built on at its peak population (greenness rule of 2026-12-21)."""
    from engine import demand, greenness as G, mammals as M
    lv = G.with_growth_land({}, max(demand.load()["growth"]), M.load()["mix"], M.load()["population0"])
    return lv["built_sprawl_acres"] + lv["built_medium_acres"]


def main() -> None:
    st = E.store()
    if st is None or st["problems"]:
        raise SystemExit(f"store missing or failed its checks: {st and st['problems']}")
    years = np.array(st["years"])
    singles = [c for c in st["combos"] if len(c) == 1]
    rows = []
    for c in singles:
        h = E.headline(c, "middle", False)
        rows.append([c[0]] + [f"{h['outputs'][o]['futures_helped']}/{h['outputs'][o]['futures_harmed']}" for o in OUTS])
    with (GENERATED / "ensemble_helps.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario"] + [f"{o}_helped/harmed_of_30" for o in OUTS])
        w.writerows(rows)
    tex = ["\\begin{tabular}{l" + "r" * len(OUTS) + "}", "\\hline",
           "Scenario & " + " & ".join(SHORT[o] for o in OUTS) + " \\\\", "\\hline"]
    tex += [" & ".join(r).replace("/", " / ") + " \\\\" for r in rows]
    tex += ["\\hline", "\\end{tabular}"]
    (GENERATED / "ensemble_helps_table.tex").write_text("\n".join(tex) + "\n")

    P = json.loads(E.PARAMS_PATH.read_text())["summary"]
    s = st["series"]
    bi, si = st["index"][()], st["settings"].index(["middle", False])
    city = st["lines"][bi, si, s.index("urban_groundwater"), :, -1]
    avra = st["lines"][bi, si, s.index("recharge_groundwater"), :, -1]
    ub = E.headline((), "middle", False)["until"]
    # every combination: how often does any policy help the city's water table in all 30 futures
    combos = [c for c in st["combos"] if c]
    city30 = sum(E.headline(c, "middle", False)["outputs"]["urban_groundwater"]["futures_helped"] == 30 for c in combos)
    w3 = E.headline(("W-3",), "middle", False)["outputs"]
    p1 = E.headline(("P-1",), "middle", False)
    exp = list(csv.DictReader((GENERATED / "expectations_ensemble.csv").open()))
    from pipeline.expectations_report import wildlife
    scen = [r for r in exp if r["row"] not in ("middle", "dry+drought", "wet")]
    by = {(r["row"], r["output"]): r for r in scen}
    scored = [r["exhibit_score"] for r in scen if r["output"] not in ("birds", "mammals")]
    scored += [wildlife(by[c, "birds"]["exhibit_score"], by[c, "mammals"]["exhibit_score"])
               for c in {r["row"] for r in scen}]  # the sheet has one wildlife cell
    agree = Counter(scored)
    first = lambda u: str(u["first_year"]) if u["first_year"] else "not by 2100"
    m = "".join([
        macro("EnsReplicates", 50), macro("EnsMembers", 250),
        macro("EnsSyRechargeLo", f"{P['sy_recharge']['p10']:.3f}"), macro("EnsSyRechargeHi", f"{P['sy_recharge']['p90']:.3f}"),
        macro("EnsSyCityLo", f"{P['sy_city']['p10']:.3f}"), macro("EnsSyCityHi", f"{P['sy_city']['p90']:.3f}"),
        macro("EnsNCityLo", f"{-P['n_city']['p90']:,.0f}"), macro("EnsNCityHi", f"{-P['n_city']['p10']:,.0f}"),
        macro("EnsNRechargeLo", f"{P['n_recharge']['p10']:,.0f}"), macro("EnsNRechargeHi", f"{P['n_recharge']['p90']:,.0f}"),
        macro("EnsCityMed", f"{city[0]:.0f}"), macro("EnsCityLo", f"{city[1]:.0f}"), macro("EnsCityHi", f"{city[2]:.0f}"),
        macro("EnsAvraMed", f"{avra[0]:.0f}"), macro("EnsAvraLo", f"{avra[1]:.0f}"), macro("EnsAvraHi", f"{avra[2]:.0f}"),
        macro("EnsBauFireHigh", first(ub["wildfire_high"])), macro("EnsBauMammals", first(ub["mammals_90"])),
        macro("EnsBauBirds", first(ub["birds_90"])), macro("EnsBauCityWells", first(ub["city_wells_10pct"])),
        macro("EnsBauCityWellsShare", f"{100 * ub['city_wells_10pct']['members_crossing']:.0f}"),
        macro("EnsPOneMammals", first(p1["until"]["mammals_90"])), macro("EnsPOneBirds", first(p1["until"]["birds_90"])),
        macro("EnsCityAllThirty", city30), macro("EnsCombos", len(combos)),
        macro("EnsWThreeCity", w3["urban_groundwater"]["futures_helped"]),
        macro("EnsWThreeAvraHarm", w3["recharge_groundwater"]["futures_harmed"]),
        macro("EnsExpAgree", agree["agrees"]), macro("EnsExpOf", len(scored)),
        macro("EnsPFiveGreen", f"{E.headline(('P-5',), 'middle', False)['outputs']['greenness']['median_change']:.2f}"),
        macro("EnsBauGrowthAcres", f"{growth_acres():,.0f}"),
        macro("EnsStoreMB", f"{E.STORE_PATH.stat().st_size / 1e6:.1f}"),
    ])
    (GENERATED / "ensemble_numbers.tex").write_text(m)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, key, title in zip(axes, ("urban_groundwater", "recharge_groundwater"), ("City", "Avra Valley")):
        k = s.index(key)
        for combo, color, label in (((), "0.3", "Business as usual"), (("P-1",), "C3", "P-1"),
                                    (("W-3",), "C0", "W-3"), (("W-1",), "C2", "W-1")):
            ci = st["index"][combo]
            med, lo, hi = st["lines"][ci, si, k]
            ax.fill_between(years, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(years, med, color=color, lw=1.5, label=label)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_ylabel("Depth to water (ft)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "ensemble_lines.pdf")
    print(m)


if __name__ == "__main__":
    main()
