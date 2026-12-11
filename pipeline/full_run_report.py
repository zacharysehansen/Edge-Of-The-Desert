"""First full run results for the publication (tickets 11, 12 and 13).

Run with  python -m pipeline.full_run_report  (after engine_data_report).
Writes publication/generated/full_run_2100.csv and full_run_numbers.tex, and
publication/figures/full_run.pdf.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from engine import groundwater as G, scenarios  # noqa: E402
from pipeline.paths import FIGURES, GENERATED  # noqa: E402

FUTURES = ("dry", "middle", "wet")
CASES = {"": [], "WOne": ["W-1"], "WThree": ["W-3"]}
TAG = {"dry": "Dry", "middle": "Middle", "wet": "Wet"}


def main():
    rows, res = [], {}
    for f in FUTURES:
        for d in (False, True):
            for name, codes in CASES.items():
                r = G.run(codes, f, d)
                res[(f, d, name)] = r
                o = r["outputs"]
                rows.append(dict(future=f, drought=d, scenario=" ".join(codes) or "business as usual",
                                 urban_ft=o["urban_groundwater"]["final"]["scenario"],
                                 urban_bau_ft=o["urban_groundwater"]["final"]["bau"],
                                 recharge_ft=o["recharge_groundwater"]["final"]["scenario"],
                                 recharge_bau_ft=o["recharge_groundwater"]["final"]["bau"],
                                 unmet_af_2100=r["accounts"]["unmet"][-1],
                                 credits_af_2100=r["accounts"]["credits"][-1]))
    t = pd.DataFrame(rows)
    t.to_csv(GENERATED / "full_run_2100.csv", index=False, float_format="%.1f")

    def mac(n, v):
        return f"\\newcommand{{\\Run{n}}}{{{v}}}\n"

    o = "% Written by pipeline/full_run_report.py. Do not edit.\n"
    first = res[("middle", False, "")]["outputs"]
    o += mac("UrbanStart", f"{first['urban_groundwater']['scenario'][0]:.0f}")
    o += mac("RechargeStart", f"{first['recharge_groundwater']['scenario'][0]:.0f}")
    for f in FUTURES:
        r = t[(t.future == f) & ~t.drought].set_index("scenario")
        b = r.loc["business as usual"]
        o += mac(f"Urban{TAG[f]}", f"{b.urban_ft:.0f}")
        o += mac(f"Recharge{TAG[f]}", f"{b.recharge_ft:.0f}")
        o += mac(f"WOneRecharge{TAG[f]}", f"{b.recharge_ft - r.loc['W-1'].recharge_ft:.0f}")
        o += mac(f"WOneUrban{TAG[f]}", f"{r.loc['W-1'].urban_ft - b.urban_ft:.0f}")
        o += mac(f"WThreeUrban{TAG[f]}", f"{b.urban_ft - r.loc['W-3'].urban_ft:.0f}")
        o += mac(f"WThreeUnmet{TAG[f]}", f"{r.loc['W-3'].unmet_af_2100:,.0f}")
        o += mac(f"Credits{TAG[f]}", f"{b.credits_af_2100:,.0f}")
    w1 = t[t.scenario == "W-1"].merge(t[t.scenario == "business as usual"], on=["future", "drought"])
    w3 = t[t.scenario == "W-3"].merge(t[t.scenario == "business as usual"], on=["future", "drought"])
    o += mac("WOnePass", int((w1.recharge_ft_x < w1.recharge_ft_y).sum()))
    o += mac("WThreePass", int((w3.urban_ft_x <= w3.urban_ft_y + 1e-6).sum()))
    o += mac("Settings", len(w1))
    # wells at risk (ticket 13)
    def share(r, key, which):
        return 100 * r["outputs"][key]["wells"][f"{which}_share"][-1]

    for f in FUTURES:
        b = res[(f, False, "")]
        o += mac(f"WellsUrban{TAG[f]}", f"{share(b, 'urban_groundwater', 'bau'):.0f}")
        o += mac(f"WellsRecharge{TAG[f]}", f"{share(b, 'recharge_groundwater', 'bau'):.0f}")
        o += mac(f"WellsWOneUrban{TAG[f]}", f"{share(res[(f, False, 'WOne')], 'urban_groundwater', 'scenario'):.0f}")
        p1 = G.run(["P-1"], f, False)["outputs"]["urban_groundwater"]["wells"]
        o += mac(f"WellsPOneUrban{TAG[f]}", f"{100 * p1['scenario_share'][-1]:.0f}")
        o += mac(f"WellsPOneYear{TAG[f]}", p1["first_past"]["scenario"] or "never")
    worst = max(max(r["outputs"][k]["wells"]["bau_share"]) for r in
                (res[(f, d, "")] for f in FUTURES for d in (False, True))
                for k in ("urban_groundwater", "recharge_groundwater"))
    o += mac("WellsBauMax", f"{100 * worst:.0f}")
    # demand (ticket 12): business as usual's demand and the demand scenarios against it
    for f in FUTURES:
        b = res[(f, False, "")]
        acc = b["accounts"]
        o += mac(f"DemandFirst{TAG[f]}", f"{acc['demand'][0]:,.0f}")
        o += mac(f"DemandLast{TAG[f]}", f"{acc['demand'][-1]:,.0f}")
        o += mac(f"GpcdLast{TAG[f]}", f"{acc['gpcd'][-1]:.0f}")
        o += mac(f"GroundwaterLast{TAG[f]}", f"{acc['groundwater'][-1]:,.0f}")
        base = b["outputs"]["urban_groundwater"]["final"]["scenario"]
        for code, key in (("P-1", "POne"), ("P-2", "PTwo"), ("P-5", "PFive"), ("W-4", "WFour"), ("W-5", "WFive")):
            r = G.run([code], f, False)
            o += mac(f"{key}Urban{TAG[f]}", f"{abs(r['outputs']['urban_groundwater']['final']['scenario'] - base):.0f}")
            o += mac(f"{key}Demand{TAG[f]}", f"{abs(r['accounts']['demand'][-1] - acc['demand'][-1]):,.0f}")
    # greenness (ticket 14): business as usual's index in 2100 and the largest scenario effect on it
    codes = [sc["code"] for sc in scenarios.scenario_list()]
    biggest = 0.0
    golf = {"E-4": "EFour", "E-5": "EFive"}   # the scenarios that retire golf courses (golf rule, 2026-12-10)
    bird_golf = 0.0
    for f in FUTURES:
        g = res[(f, False, "")]["outputs"]["greenness"]
        o += mac(f"GreenLast{TAG[f]}", f"{g['bau_index'][-1]:.0f}")
        o += mac(f"GreenMin{TAG[f]}", f"{min(g['bau_index']):.0f}")
        for c in codes:
            out = G.run([c], f, False)["outputs"]
            gi = out["greenness"]
            if c in golf:
                if f == "middle":
                    o += mac(f"{golf[c]}Green", f"{abs(gi['index'][-1] - gi['bau_index'][-1]):.1f}")
                    b = out["birds"]
                    o += mac(f"{golf[c]}Birds", f"{abs(b['scenario'][-1] - b['bau'][-1]):.1f}")
                    o += mac(f"{golf[c]}Rip", f"{abs(b['riparian'][-1] - b['riparian_bau'][-1]):.1f}")
                bird_golf = max(bird_golf, abs(out["birds"]["scenario"][-1] - out["birds"]["bau"][-1]))
                continue
            biggest = max(biggest, max(abs(a - b) for a, b in zip(gi["index"], gi["bau_index"])))
    o += mac("GreenScenarioMax", f"{biggest:.1f}")
    o += mac("GolfBirdsMax", f"{bird_golf:.1f}")
    # birds (ticket 17)
    for f in FUTURES:
        b = res[(f, False, "")]["outputs"]["birds"]
        o += mac(f"BirdsLast{TAG[f]}", f"{b['bau'][-1]:.0f}")
        o += mac(f"BirdsRipLast{TAG[f]}", f"{b['riparian_bau'][-1]:.0f}")
        w2 = G.run(["W-2"], f, False)["outputs"]["birds"]
        o += mac(f"WTwoRip{TAG[f]}", f"{w2['riparian'][-1] - w2['riparian_bau'][-1]:.1f}")
    # river and fish (ticket 16)
    for f in FUTURES:
        b = res[(f, False, "")]
        # miles flowing in June are the fish output; the river output is flow in acre feet since 2026-12-11
        o += mac(f"RiverLast{TAG[f]}", f"{b['outputs']['fish']['bau'][-1]:.1f}")
        o += mac(f"RiverFlowLast{TAG[f]}", f"{b['outputs']['river']['bau'][-1]:,.0f}")
        for code, key in (("W-2", "WTwo"), ("P-5", "PFive"), ("P-1", "POne")):
            r = G.run([code], f, False)
            o += mac(f"{key}River{TAG[f]}", f"{abs(r['outputs']['fish']['final']['diff']):.1f}")
            o += mac(f"{key}RiverFlow{TAG[f]}", f"{abs(r['outputs']['river']['final']['diff']):,.0f}")
        w2 = G.run(["W-2"], f, False)["outputs"]["urban_groundwater"]["final"]
        o += mac(f"WTwoUrban{TAG[f]}", f"{abs(w2['diff']):.1f}")
        o += mac(f"WTwoUrbanWay{TAG[f]}", "deeper" if w2["diff"] > 0 else "shallower")
    o += mac("PeopleFirst", f"{acc['people'][0]:,.0f}")
    o += mac("PeopleLast", f"{acc['people'][-1]:,.0f}")
    o += mac("PeoplePeak", f"{max(acc['people']):,.0f}")
    (GENERATED / "full_run_numbers.tex").write_text(o)
    figure(res, FIGURES / "full_run.pdf")
    print(t.round(1).to_string())
    print(o)


def figure(res, out):
    col = {"": "#191919", "WOne": "#257de0", "WThree": "#f47230"}
    lab = {"": "Business as usual", "WOne": "W-1, bank CAP water", "WThree": "W-3, safe yield in the city"}
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True, sharey="row")
    for j, f in enumerate(FUTURES):
        for i, key in enumerate(("urban_groundwater", "recharge_groundwater")):
            ax = axes[i, j]
            for name in CASES:
                r = res[(f, False, name)]
                o = r["outputs"][key]
                if name == "":
                    ax.fill_between(r["years"], o["band_low"], o["band_high"], color="#191919", alpha=0.08, lw=0)
                ax.plot(r["years"], o["scenario"], color=col[name], lw=1.8, label=lab[name])
            ax.invert_yaxis() if j == 0 else None
            ax.set_title(f"{f.capitalize()} future, {'city' if i == 0 else 'recharge zone'}",
                         fontsize=9, loc="left", color="#191919")
            ax.grid(axis="y", color="#e0e0e0", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors="#666666", labelsize=8)
        axes[0, 0].set_ylabel("Depth to water (ft)", fontsize=9)
        axes[1, 0].set_ylabel("Depth to water (ft)", fontsize=9)
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
