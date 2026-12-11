"""Numbers for the revisions of December 11, 2026 (results, sec:dec11).

Reruns the four tests from their caches (plant cover, storm flow, birds and
paving, homes near fires), the engine's middle future for the scenarios that
changed, and the comparison with the team's expectation sheet, and writes
publication/generated/dec11_numbers.tex.

    python -I pipeline/revision_dec11_report.py
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import fire, greenness as green, groundwater as gw, scenarios  # noqa: E402
from pipeline import birds_paving, fire_homes, fire_weather, greenness_weather, plant_cover, plant_cover_towns  # noqa: E402
from pipeline import storm_flow, wastewater_flow  # noqa: E402
from pipeline import expectations_report as X  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402

# Annual NLCD class 24 (developed, high intensity) acres in Tucson's 2020 urban area, Earth Engine,
# read 2026-12-11 (the basis of E-3's acres in engine/scenarios.json)
HIGH_ACRES_1985, HIGH_ACRES_2024 = 4857, 9193
SHEET_CELLS_CHANGED = 12


def mac(name: str, value) -> str:
    return f"\\newcommand{{\\Dec{name}}}{{{value}}}\n"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    o = "% Written by pipeline/revision_dec11_report.py. Do not edit.\n"
    pc = plant_cover.sealed()
    names = {21: "Open", 22: "Low", 23: "Medium", 24: "High"}
    o += mac("PcCities", pc["cities"]) + mac("PcWins", pc["wins"])
    o += mac("PcError", f"{pc['error']:.2f}") + mac("PcErrorNone", f"{pc['error_none']:.2f}")
    o += mac("PcShuffled", f"{pc['shuffled']:.3f}") + mac("PcBoot", f"{pc['boot']:.3f}")
    for k, n in names.items():
        c = pc["classes"][k]
        o += mac(f"Pc{n}", f"{abs(c['median']):.1f}") + mac(f"Pc{n}Greener", c["greener"]) + mac(f"Pc{n}N", c["cities"])
        o += mac(f"PcTucson{n}", f"{abs(pc['tucson'][k]):.1f}")
    o += mac("PcTucsonDesert", f"{pc['tucson_desert']:.1f}") + mac("PcOtherDesert", f"{pc['desert_median_other']:.1f}")
    o += mac("PcRHigh", f"{abs(pc['r_high']):.2f}")

    gwx = greenness_weather.check()
    lin = gwx[greenness_weather.CHOSEN]
    o += mac("WxForms", len(gwx)) + mac("WxChanges", lin["changes"]) + mac("WxError", f"{lin['error']:.4f}")
    o += mac("WxErrorNone", f"{lin['error_none']:.4f}") + mac("WxWins", lin["wins"])
    o += mac("WxBestOther", f"{min(r['error'] for k, r in gwx.items() if k != greenness_weather.CHOSEN):.4f}")
    o += mac("WxTemp", f"{abs(lin['coef']['temp_f']):.4f}") + mac("WxSummer", f"{lin['coef']['rain_summer_in']:.4f}")
    o += mac("WxWinter", f"{lin['coef']['rain_winter_in']:.4f}")

    pt = plant_cover_towns.check()
    o += mac("PtTowns", pt["towns"]) + mac("PtGreen", pt["green"]) + mac("PtDesertMedian", f"{pt['desert_median']:.1f}")
    o += mac("PtMediumCorr", f"{abs(pt['medium_corr']):.2f}") + mac("PtMediumN", pt["medium_n"])
    o += mac("PtAllTucson", f"{pt['all_tucson']:.1f}") + mac("PtAllMedian", f"{pt['all_median']:.1f}")
    o += mac("PtAllNothing", f"{pt['all_nothing']:.1f}")
    gt = pt["green_towns"]
    o += mac("PtGreenWins", sum(v["tucson"] < v["median"] for v in gt.values()))
    for c, n in (("Corona de Tucson, AZ", "Corona"), ("Alpine, TX", "Alpine"), ("Gold Canyon, AZ", "Gold")):
        o += mac(f"Pt{n}Tucson", f"{gt[c]['tucson']:.1f}") + mac(f"Pt{n}Median", f"{gt[c]['median']:.1f}")
        o += mac(f"Pt{n}Desert", f"{gt[c]['desert']:.1f}")

    fw, fe = fire_weather.check(), fire_weather.engine_form()
    o += mac("FwTowns", fw["towns"]) + mac("FwFires", fw["fires"]) + mac("FwSlope", f"{fw['slope']:.2f}")
    o += mac("FwChange", f"{fw['change']:.2f}") + mac("FwChangeNone", f"{fw['change_none']:.2f}")
    o += mac("FwDev", f"{fw['deviance']:,.0f}") + mac("FwDevNone", f"{fw['deviance_none']:,.0f}")
    o += mac("FwBoot", f"{fw['boot']:.3f}") + mac("FwShuffled", f"{fw['shuffled']:.3f}")
    o += mac("FeShrink", f"{fe['shrink']:.1f}") + mac("FeChange", f"{fe['change']:.2f}") + mac("FeChangeNone", f"{fe['change_none']:.2f}")
    o += mac("FeDev", f"{fe['deviance']:,.0f}") + mac("FeDevNone", f"{fe['deviance_none']:,.0f}")

    st = storm_flow.check()
    o += mac("StormB", f"{st['b']:.2f}") + mac("StormFitYears", st["fit_years"]) + mac("StormYears", st["sealed_years"])
    o += mac("StormFirst", st["first"]) + mac("StormLast", st["last"])
    o += mac("StormChange", f"{st['change']:.2f}") + mac("StormChangeNone", f"{st['change_none']:.2f}")
    o += mac("StormLevel", f"{st['level']:.2f}") + mac("StormLevelMean", f"{st['level_mean']:.2f}")

    bp = birds_paving.main()
    o += mac("BirdsPerTen", f"{100 * (1 - math.exp(bp['slope'])):.1f}")
    o += mac("BirdsPlaces", bp["places"]) + mac("BirdsWins", bp["wins"]) + mac("BirdsLocations", f"{bp['locations']:,}")
    o += mac("BirdsError", f"{bp['error']:.1f}") + mac("BirdsErrorNone", f"{bp['error_none']:.1f}")
    o += mac("BirdsShuffled", f"{bp['shuffled']:.3f}") + mac("BirdsBoot", f"{bp['boot']:.3f}")

    fh = fire_homes.check()
    o += mac("HomesCities", fh["cities"]) + mac("HomesWins", fh["wins"])
    o += mac("HomesError", f"{fh['error']:.2f}") + mac("HomesErrorNone", f"{fh['error_none']:.2f}")
    o += mac("HomesShuffled", f"{fh['shuffled']:.2f}") + mac("HomesBoot", f"{fh['boot']:.3f}")

    ww = wastewater_flow.check()
    for k, n in (("las_vegas", "Lv"), ("tucson", "Tuc")):
        w = ww[k]
        o += mac(f"Ww{n}First", w["first"]) + mac(f"Ww{n}Last", w["last"]) + mac(f"Ww{n}Years", w["years"])
        o += mac(f"Ww{n}Error", f"{w['error']:.3f}") + mac(f"Ww{n}ErrorNone", f"{w['error_none']:.3f}")
        o += mac(f"Ww{n}Slope", f"{w['slope']:.2f}") + mac(f"Ww{n}SlopeLo", f"{abs(w['slope_lo']):.2f}")
        o += mac(f"Ww{n}SlopeLoWay", "below" if w["slope_lo"] < 0 else "above") + mac(f"Ww{n}SlopeHi", f"{w['slope_hi']:.2f}")

    # the engine, middle future, megadrought off
    runs = {c: gw.run([c] if c else [], "middle", False) for c in ("", "P-1", "P-2", "P-5", "E-1", "E-2", "E-3")}

    def diff(c, out):
        return runs[c]["outputs"][out]["final"]["diff"]
    for c, n in (("P-1", "POne"), ("P-2", "PTwo"), ("P-5", "PFive"), ("E-1", "EOne"), ("E-2", "ETwo"), ("E-3", "EThree")):
        o += mac(f"Green{n}", f"{abs(diff(c, 'greenness')):.2f}")
        o += mac(f"Birds{n}", f"{abs(diff(c, 'birds')):.1f}")
        o += mac(f"Urban{n}", f"{abs(diff(c, 'urban_groundwater')):.1f}")
    for c, n in (("P-1", "POne"), ("P-2", "PTwo"), ("E-1", "EOne")):
        o += mac(f"Built{n}", f"{abs(runs[c]['outputs']['greenness']['built_land']):.1f}")
    o += mac("RiverEOne", f"{-diff('E-1', 'river'):,.0f}") + mac("FishEOne", f"{-diff('E-1', 'fish'):.1f}")
    o += mac("RiverPOne", f"{diff('P-1', 'river'):,.0f}")
    o += mac("RiverBau", f"{runs['']['outputs']['river']['bau'][-1]:,.0f}")
    r = runs[""]["outputs"]["wildfire"]["range"]
    o += mac("FireMildest", f"{r['mildest']:.1f}") + mac("FireWorst", f"{r['worst']:.1f}")
    o += mac("FireMean", f"{r['mean']:.1f}") + mac("FireHighPct", f"{100 * r['high_share']:.0f}")
    lv = {s["code"]: s["levers"] for s in scenarios.load()["scenarios"]}
    o += mac("EOneAcres", f"{lv['E-1']['built_high_acres']:,.0f}") + mac("EThreeAcres", f"{lv['E-3']['built_high_acres']:,.0f}")
    o += mac("EOneAf", f"{lv['E-1']['effluent_industry_mgd'] * gw.load()['af_per_mgd']:,.0f}")
    o += mac("HighAcresFirst", f"{HIGH_ACRES_1985:,}") + mac("HighAcresLast", f"{HIGH_ACRES_2024:,}")
    o += mac("HighAcresPerYear", f"{(HIGH_ACRES_2024 - HIGH_ACRES_1985) / (2024 - 1985):.0f}")
    o += mac("UrbanAcres", f"{green.load()['urban_area_acres']:,.0f}")

    # the expectation sheet
    exhibit, sheet, climate = X.compute()
    pol, pol_sheet = [], []
    for c in X.ROWS:
        got = {}
        for out, (col, same) in X.OUTPUTS.items():
            _, agrees = X.SHEET[f"{col}{X.ROWS[c]}"]
            got[out] = (X.score(exhibit[c, "middle", False][out], same, agrees), X.score(sheet[c][out], same, agrees))
        for out in got:
            if out not in ("birds", "mammals"):
                pol.append(got[out][0])
                pol_sheet.append(got[out][1])
        pol.append(X.wildlife(got["birds"][0], got["mammals"][0]))
        pol_sheet.append(X.wildlife(got["birds"][1], got["mammals"][1]))
    o += mac("SheetCells", len(pol)) + mac("SheetAgrees", Counter(pol)["agrees"])
    o += mac("SheetAgreesBaseline", Counter(pol_sheet)["agrees"]) + mac("SheetTooSmall", Counter(pol)["too small"])
    clim = []
    for k, (r_, _, _) in X.CLIMATE.items():
        got = {}
        for out, (col, same) in X.OUTPUTS.items():
            _, agrees = X.SHEET[f"{col}{r_}"]
            got[out] = "not scored" if agrees is None else X.score(climate[k][out], same, agrees)
        clim += [v for o_, v in got.items() if o_ not in ("birds", "mammals")]
        clim.append(X.wildlife(got["birds"], got["mammals"]))
    scored = [v for v in clim if v != "not scored"]
    o += mac("ClimateCells", len(scored)) + mac("ClimateAgrees", Counter(scored)["agrees"])
    o += mac("SheetChanged", SHEET_CELLS_CHANGED)
    # the wet future: last 30 years' winter rain against each run's own 2013 to 2032 mean
    wr = {r: float(np.mean(v["winter_rain_ratio"][-30:])) for r, v in green.load()["climate"]["wet|off"].items()}
    sr = {r: float(np.mean(v["summer_rain_ratio"][-30:])) for r, v in green.load()["climate"]["wet|off"].items()}
    o += mac("WetRuns", len(wr)) + mac("WetDrierWinters", sum(v < 1 for v in wr.values()))
    w = 100 * (np.mean(list(wr.values())) - 1)
    o += mac("WetWinterPct", f"{abs(w):.0f}") + mac("WetWinterWord", "less" if w < 0 else "more")
    o += mac("WetSummerPct", f"{100 * (np.mean(list(sr.values())) - 1):.0f}")
    fw = climate["wet"]["wildfire"]  # percent of expected fires
    o += mac("WetFirePct", f"{abs(fw):.1f}") + mac("WetFireWord", "fewer" if fw < 0 else "more")
    (GENERATED / "dec11_numbers.tex").write_text(o)
    print(o)


if __name__ == "__main__":
    main()
