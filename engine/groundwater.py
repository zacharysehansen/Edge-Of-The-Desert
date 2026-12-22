"""The first full run: groundwater in the urban and recharge zones, 2026 to 2100 (ticket 11).

Rules are in the methodology ("First full run, fixed before building"). In
short:

- The budget is the stand in (the two zone budget of pipeline/budget2.py since
  2026-12-16, the city being the urban and river zones), restarted from its state at
  the end of 2024; 2025 runs on the 2020 to 2024 mean inputs.
- Business as usual keeps each zone's 2020 to 2024 mean inputs, with channel
  recharge from the rain submodel for the climate run, and the supply rule's
  results applied as differences from its result under 2020 to 2024
  conditions.
- Levers change inputs only, never the budget's parameters, so a later budget
  takes the same inputs.

Data: ``groundwater_data.json`` (pipeline/engine_data_report.py) and
``supply_data.json`` (pipeline/supply_report.py).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine import birds as bird, demand as dem, fire, greenness as green, mammals, river as riv, scenarios, wells, supply
from engine.contract import OUTPUT_META, output_record
from pipeline import budget as B, budget2 as b2

DATA_PATH = Path(__file__).with_name("groundwater_data.json")
OUTPUTS = {"urban_groundwater": "urban", "recharge_groundwater": "recharge"}
START = 2026
NOTE = ("From a groundwater budget that failed its held out test, used as a stand in. "
        "Read the direction and relative size, not the feet.")
GREEN_NOTE = ("How green the town and the land it grows onto are (today = 100). Rain, heat, retired golf courses and "
              "new land move it. In Tucson, large lots and parks have more plant cover than the desert they replace; denser "
              "housing has less, and commercial land much less.")
RIVER_NOTE = ("Water entering the Santa Cruz in a year: treated wastewater, which grows with the town, "
              "and storm runoff, which follows summer rain.")
FISH_NOTE = ("Miles flowing all year, where Gila topminnow and longfin dace have returned. "
             "A reach that flows in June flows all year, so this equals the June flowing miles.")
RIVER_SAME_MILES = 0.1
RIVER_SAME_AF = 500.0  # about 1 percent of a year's flow
BIRDS_NOTE = ("Native birds on a standard morning checklist in the breeding season, from eBird checklists in six "
              "desert cities (today = 100). Paving, greenness and water near each checklist move it.")
FIRE_NOTE = ("Low, medium or high against Tucson's years 1992 to 2024, from expected fires of 10 acres or more near "
             "the town. Fitted on nine desert cities; on four it never saw it beat no change in three, and it failed "
             "the pooled check because of Sierra Vista. Winter rain and buffelgrass move it; the scenarios do not. In 21 desert "
             "towns it never saw, rain timing mattered but the size of its effect did not hold up, so the range is uncertain.")
MAMMALS_NOTE = ("A declared relationship, not a fitted model: native mammal species at a wash camera fall as the "
                "land nearby is paved, from 62 cameras on Tucson's washes in 2021 and 2022 (today = 100). "
                "Paving from growth and building moves it; water levers do not.")
ZI = {z: i for i, z in enumerate(B.ZONES)}


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(DATA_PATH.read_text())


@lru_cache(maxsize=1)
def _model():
    b = load()["budget"]
    p = np.array([b["params"][n] for n in b2.NAMES])
    zone_of = np.array([b["zone_of"][z] for z in B.ZONES])
    return np.array(b["area_acres"]), p, zone_of


def _key(future: str, drought: bool) -> str:
    return f"{future}|{'on' if drought else 'off'}"


def inputs(codes: list[str], future: str, drought: bool, run_id: str) -> dict:
    """Recharge and pumping per zone and year for one climate run, and the town's accounts."""
    d = load()
    if future not in supply.FUTURES:
        raise ValueError(f"unknown climate future {future!r}")
    sched = scenarios.make_schedule(codes)
    channel = np.array(d["channel_af"][_key(future, drought)][run_id])
    years = np.array([START - 1] + d["years"])
    base = {t: np.array(v) for t, v in d["base_terms_af"].items()}
    base_in = sum(v for t, v in base.items() if t != "pumping")
    town = d["town"]
    s0 = supply.Supply(town["demand_af"], town["cap_delivered_af"], town["cap_used_af"],
                       town["reclaimed_af"], town["groundwater_af"])  # actual, 2020 to 2024
    share = np.array([0.0, town["well_share"]["urban"], town["well_share"]["river"]])
    ag = np.array(d["ag_share"])
    cut = supply.load()["cut_to_aquifer"]
    credits = 0.0
    recharge, pumping = np.zeros((len(years), 3)), np.zeros((len(years), 3))
    acct = {k: np.zeros(len(years)) for k in ("demand", "cap_delivered", "cap_used", "cap_stored",
                                              "groundwater", "credits", "moved", "unmet", "people", "gpcd", "ndvi", "greenness",
                                              "river_flow", "river_miles", "fish_miles", "heritage_release",
                                              "birds", "birds_riparian", "fire_expected", "fire_class", "mammals")}
    clim = dem.climate(future, drought, run_id)
    gclim = green.climate(future, drought, run_id)
    for t, year in enumerate(years):
        ch = np.array(d["base_channel_af"]) if year < START else channel[t - 1]
        rch = base_in + ch
        pmp = base["pumping"].copy()
        if year >= START:
            i = year - START
            lv = sched(i)
            tw = dem.town(int(year), lv, clim["dtemp_f"][i], clim["drain_in"][i])
            demand = max(town["demand_af"] * tw["ratio"] + lv["municipal_mgd"] * d["af_per_mgd"], 0.0)
            cap = supply.cap_delivery(future, drought, int(year))
            bank = lv["cap_bank_share"]
            # W-2 releases reclaimed water at the Heritage outfall; the town has that much less to use
            heritage = min(lv["heritage_release_mgd"] * d["af_per_mgd"], town["reclaimed_af"])
            # industry cooled with effluent takes it from the northwest discharge (E-1, Project Blue's reclaimed plan)
            rv = riv.town(tw["people"] / dem.load()["population0"], heritage, gclim["summer_rain_ratio"][i],
                          lv["effluent_industry_mgd"] * d["af_per_mgd"])
            sp = supply.allocate(demand, cap * (1 - bank), town["reclaimed_af"] - heritage)
            cap_used = sp.cap_used
            stored = cap - cap_used
            # CAP recharge changes in each zone in proportion to its 2020 to 2024 CAP recharge (rule 2026-12-22;
            # was all in the recharge zone), with Avra Valley's facilities held below their permit
            crb = np.array(d["cap_recharge_af"])
            crn = crb * cap / s0.cap_delivered
            crn[ZI["recharge"]] = min(crn[ZI["recharge"]], d["avra_permitted_af"])
            rch += crn - crb
            # recovered CAP comes from each zone's recovery wells in its 2020 to 2024 share
            # (ADWR's Clearwater records, 2026-12-16; was all from the recharge zone)
            pmp += (cap_used - s0.cap_used) * np.array(d["recovery_share"])
            # more groundwater is pumped from the zones by share; less scales each zone's town wells down in
            # proportion, so a smaller cut always leaves more pumping (fixed 2026-12-11: clamping a share of the
            # cut at a zone's wells hid up to 22,000 acre feet a year of demand)
            wells = np.array([0.0, town["wells_af"]["urban"], town["wells_af"]["river"]])
            if sp.groundwater >= s0.groundwater:
                pmp += (sp.groundwater - s0.groundwater) * share
            else:
                pmp += wells * (sp.groundwater / s0.groundwater - 1.0)
            pmp += np.maximum(lv["irrigation_mgd"] * d["af_per_mgd"] * ag, -np.array(d["irrigation_af"]))
            rch[ZI["urban"]] += lv["recharge_mgd"] * d["af_per_mgd"]
            rch[ZI["river"]] += rv["recharge_change_af"]
            credits += stored * (1 - cut)
            moved = unmet = 0.0
            if lv["urban_safe_yield"] > 0:
                # the switch ramps in: the share of pumping above the cap that is removed
                u = ZI["urban"]
                cap_u = ch[u] + base["recharge_mountain_front"][u] + base["recharge_incidental"][u]
                over = max(pmp[u] - cap_u, 0.0) * lv["urban_safe_yield"]
                moved = min(credits, over)
                unmet = over - moved
                credits -= moved
                pmp[u] -= over
                pmp[ZI["recharge"]] += moved
            # town wells beyond CAP and reclaimed water draw credits on paper
            credits = max(credits - (sp.groundwater - unmet - moved), 0.0)
            # birds: temperature held at 2020 to 2024 (methodology, amendment after projecting, 2026-12-09)
            ndvi = green.ndvi(green.inputs(lv, tw["green_gpcd"], gclim["dtemp_f"][i],
                                           gclim["summer_rain_ratio"][i], gclim["winter_rain_ratio"][i]))
            ndvi += green.golf_change(lv)
            # birds are counted at today's checklist places, so land built elsewhere does not reach them
            growth_max = max(dem.load()["growth"][: i + 1])
            greenness = green.index(ndvi) + green.growth_change(
                green.with_growth_land(lv, growth_max, mammals.load()["mix"], mammals.load()["population0"]))
            paving = bird.paving_factor(mammals.impervious(mammals.acres_paved(lv, dem.load()["growth"][i]))
                                        - mammals.load()["impervious0"])
            # weather and buffelgrass only: the effect of new homes did not hold up (pipeline/fire_homes.py; user, 2026-12-11)
            fx = fire.expected(int(year), fire.load()["suburb0"], gclim["winter_rain_ratio"][i])
            for k, v in (("demand", demand), ("cap_delivered", cap), ("cap_used", cap_used),
                         ("cap_stored", stored), ("groundwater", sp.groundwater), ("credits", credits),
                         ("moved", moved), ("unmet", unmet), ("people", tw["people"]), ("gpcd", tw["gpcd"]), ("ndvi", ndvi), ("greenness", greenness),
                         ("river_flow", rv["flow_af"]), ("river_miles", rv["miles"]), ("fish_miles", rv["fish_miles"]),
                         ("heritage_release", heritage),
                         ("birds", bird.index("all", ndvi - green.load()["ndvi0"], 0.0, rv["reach_miles"]) * paving),
                         ("birds_riparian", bird.index("riparian", ndvi - green.load()["ndvi0"], 0.0,
                                                       rv["reach_miles"])),
                         ("fire_expected", fx), ("fire_class", fire.risk_class(fx)),
                         ("mammals", mammals.index(lv, dem.load()["growth"][i]))):
                acct[k][t] = v
        if (pmp < -1e-6).any():
            raise ValueError(f"{year}: the inputs ask for negative pumping {pmp.round()}")
        recharge[t], pumping[t] = rch, np.maximum(pmp, 0.0)
    return {"years": years, "recharge": recharge, "pumping": pumping, "accounts": acct}


def levels(codes: list[str], future: str, drought: bool, run_id: str) -> dict:
    """Depth to water (ft below land surface) per zone and year, with the inputs."""
    d = load()
    area, p, zone_of = _model()
    x = inputs(codes, future, drought, run_id)
    # inputs are in three zones; the two zone stand in runs on recharge and the city (urban + river)
    r = b2.run(area, p, b2.merge(x["recharge"] - x["pumping"]), x["years"], h0=np.array(d["h_end_2024"]))
    rise = (r["H"] - np.array(d["h_ref"]))[:, zone_of]
    depth = np.array(d["dtw_ref_ft"]) - rise
    keep = x["years"] >= START
    return {"years": x["years"][keep], "depth": depth[keep],
            "accounts": {k: v[keep] for k, v in x["accounts"].items()}}


def _verdict(diff: float, better: str, same: float) -> str:
    """Three levels (user, 2026-12-21): "same" when there is no change (under a hundredth of the output's
    "same" amount), "better-small" or "worse-small" when the change is under that amount, and "better"
    or "worse" when it is clear. A small change the right way is still a change."""
    if abs(diff) <= same / 100:
        return "same"
    way = "better" if (diff < 0) == (better == "lower") else "worse"
    return way if abs(diff) >= same else f"{way}-small"


# Levers with no pathway to an output in the engine (user, 2026-12-21): a zero there means "not modeled",
# not "no effect". Each entry: the levers that should reach the output but do not, the levers that do, and
# what the page says.
NOT_MODELED = {
    "wildfire": ({"built_sprawl_acres", "built_medium_acres", "built_high_acres", "depaved_acres",
                  "impervious_acres", "golf_desert_share", "golf_built_share", "irrigation_mgd",
                  "population_suburb", "population_core", "hold_population"}, set(),
                 "Not modeled: changes in land and housing do not reach the fire model, which runs on weather "
                 "and buffelgrass."),
    "mammals": ({"golf_desert_share", "golf_built_share", "irrigation_mgd"}, {"impervious_acres", "hold_population"},
                "Not modeled: the mammal index sees only paving, so golf courses and farms returning to desert "
                "do not reach it."),
}


def not_modeled(codes) -> dict:
    """Per output, the chosen scenarios whose effect on it is not modeled, and whether that is all of them."""
    by = {s["code"]: s for s in scenarios.load()["scenarios"]}
    out = {}
    for key, (missing, reaches, note) in NOT_MODELED.items():
        hit = [c for c in codes if any(by[c]["levers"].get(l, 0) for l in missing)]
        if hit:
            other = any(by[c]["levers"].get(l, 0) for c in codes for l in reaches)
            out[key] = {"codes": hit, "only": not other, "note": note}
    return out


def _wells(zone, years, line, base, d) -> dict:
    """Registered wells at risk under the scenario and business as usual."""
    ref = d["dtw_ref_ft"][ZI[zone]]
    sc, bu = wells.at_risk(zone, years, line, ref), wells.at_risk(zone, years, base, ref)
    head = wells.load()["share_headline"]
    return {"counted": sc["counted"][-1], "scenario": sc["at_risk"], "bau": bu["at_risk"],
            "scenario_share": sc["share"], "bau_share": bu["share"], "threshold": head,
            "first_past": {"scenario": wells.first_year_past(years, sc["share"], head),
                           "bau": wells.first_year_past(years, bu["share"], head)}}


def _series(key, acct_key, scen, bau, runs, rep, years, same, note) -> dict:
    """An output kept in the accounts (higher is better), scenario against business as usual."""
    meta = OUTPUT_META[key]
    line, base = scen[rep]["accounts"][acct_key], bau[rep]["accounts"][acct_key]
    allr = np.array([scen[r]["accounts"][acct_key] for r in runs])
    lo, hi = allr.min(axis=0), allr.max(axis=0)
    span = (float(min(lo.min(), base.min())), float(max(hi.max(), base.max())))
    verdicts = [_verdict(-(a - b), "lower", same) for a, b in zip(line, base)]
    records = [dict(output_record(key, float(v), display_min=span[0], display_max=span[1],
                                  band_low=float(l), band_high=float(h)), year=int(y))
               for y, v, l, h in zip(years, line, lo, hi)]
    return {"label": meta["label"], "unit": meta["unit"], "better": meta["better"],
            "scenario": line.tolist(), "bau": base.tolist(), "band_low": lo.tolist(), "band_high": hi.tolist(),
            "verdicts": verdicts,
            "final": {"scenario": float(line[-1]), "bau": float(base[-1]), "diff": float(line[-1] - base[-1]),
                      "verdict": verdicts[-1]},
            "note": note, "records": records}


def _greenness(scen, bau, runs, rep, years, codes=()) -> dict:
    """Urban greenness index; under one point is no change."""
    out = _series("greenness", "greenness", scen, bau, runs, rep, years, 1.0, GREEN_NOTE)
    out["index"], out["bau_index"] = out["scenario"], out["bau"]
    out["built_land"] = green.built_land_change(scenarios.full_strength(codes))
    return out


def _wildfire(scen, bau, runs, rep, years) -> dict:
    """Wildfire risk class (lower is better); any change of class is a change."""
    meta = OUTPUT_META["wildfire"]
    line, base = scen[rep]["accounts"]["fire_class"], bau[rep]["accounts"]["fire_class"]
    allr = np.array([scen[r]["accounts"]["fire_class"] for r in runs])
    lo, hi = allr.min(axis=0), allr.max(axis=0)
    verdicts = [_verdict(a - b, "lower", 0.5) for a, b in zip(line, base)]
    records = [dict(output_record("wildfire", float(v), display_min=1.0, display_max=3.0,
                                  band_low=float(l), band_high=float(h)), year=int(y))
               for y, v, l, h in zip(years, line, lo, hi)]
    ex, exb = scen[rep]["accounts"]["fire_expected"], bau[rep]["accounts"]["fire_expected"]
    years_all = np.array([scen[r]["accounts"]["fire_expected"][1:] for r in runs])
    high = float((np.array([scen[r]["accounts"]["fire_class"][1:] for r in runs]) == 3).mean())
    return {"label": meta["label"], "unit": meta["unit"], "better": meta["better"],
            "scenario": line.tolist(), "bau": base.tolist(), "band_low": lo.tolist(), "band_high": hi.tolist(),
            "verdicts": verdicts,
            "final": {"scenario": float(line[-1]), "bau": float(base[-1]), "diff": float(line[-1] - base[-1]),
                      "verdict": verdicts[-1]},
            "range": {"mildest": float(years_all.min()), "worst": float(years_all.max()),
                      "mean": float(years_all.mean()), "high_share": high},
            "expected": ex.tolist(), "expected_bau": exb.tolist(),
            "note": FIRE_NOTE, "records": records}


def _unmet(scen: dict, runs: list, years: np.ndarray) -> dict | None:
    """Demand the pumping cap leaves unsupplied (W-3 with no credits left), over the climate runs.

    None when no run leaves any demand unmet. Unmet demand does not depend on the fitted
    parameter sets, so the five climate runs are its whole spread."""
    u = np.array([scen[r]["accounts"]["unmet"] for r in runs], dtype=float)
    dem = np.array([scen[r]["accounts"]["demand"] for r in runs], dtype=float)
    if not np.isfinite(u).all() or not np.isfinite(dem).all() or (dem <= 0).any():
        raise ValueError("unmet demand or demand is missing, infinite or not positive")
    if (u < 0).any():
        raise ValueError("unmet demand below zero")
    if not u.any():
        return None
    med = np.median(u, axis=0)
    share = np.median(u / dem, axis=0)
    k = int(np.argmax(med))
    return {"median": med.tolist(), "low": u.min(axis=0).tolist(), "high": u.max(axis=0).tolist(),
            "share": share.tolist(), "final": float(med[-1]), "final_share": float(share[-1]),
            "peak": float(med[k]), "peak_year": int(years[k]),
            "note": "Demand the city cannot supply once pumping is capped at safe yield and no banked "
                    "CAP credits are left; median of the five climate runs."}


def run(codes: list[str], future: str = "middle", drought: bool = False) -> dict:
    """Scenario against business as usual under the same climate runs."""
    scenarios.check_combination(codes)
    d = load()
    runs = list(d["channel_af"][_key(future, drought)])
    rep = d["representative_run"][future]
    scen = {r: levels(codes, future, drought, r) for r in runs}
    bau = {r: levels([], future, drought, r) for r in runs}
    years = scen[rep]["years"]
    outputs = {}
    for key, zone in OUTPUTS.items():
        meta = OUTPUT_META[key]
        i = ZI[zone]
        line, base = scen[rep]["depth"][:, i], bau[rep]["depth"][:, i]
        allr = np.array([scen[r]["depth"][:, i] for r in runs])
        lo, hi = allr.min(axis=0), allr.max(axis=0)
        span = (float(min(lo.min(), base.min())), float(max(hi.max(), base.max())))
        verdicts = [_verdict(a - b, meta["better"], d["same_ft"]) for a, b in zip(line, base)]
        records = [dict(output_record(key, float(v), display_min=span[0], display_max=span[1],
                                      band_low=float(l), band_high=float(h)), year=int(y))
                   for y, v, l, h in zip(years, line, lo, hi)]
        outputs[key] = {
            "label": meta["label"], "unit": meta["unit"], "better": meta["better"],
            "scenario": line.tolist(), "bau": base.tolist(),
            "band_low": lo.tolist(), "band_high": hi.tolist(), "verdicts": verdicts,
            "final": {"scenario": float(line[-1]), "bau": float(base[-1]),
                      "diff": float(line[-1] - base[-1]), "verdict": verdicts[-1]},
            "note": NOTE, "records": records,
            "wells": _wells(zone, years, line, base, d),
        }
    outputs["greenness"] = _greenness(scen, bau, runs, rep, years, codes)
    outputs["river"] = _series("river", "river_flow", scen, bau, runs, rep, years, RIVER_SAME_AF, RIVER_NOTE)
    outputs["fish"] = _series("fish", "fish_miles", scen, bau, runs, rep, years, RIVER_SAME_MILES, FISH_NOTE)
    outputs["birds"] = _series("birds", "birds", scen, bau, runs, rep, years, 1.0, BIRDS_NOTE)
    outputs["wildfire"] = _wildfire(scen, bau, runs, rep, years)
    outputs["wildfire"]["large"] = fire.large(future)
    outputs["mammals"] = _series("mammals", "mammals", scen, bau, runs, rep, years, 1.0, MAMMALS_NOTE)
    for key, nm in not_modeled(codes).items():
        outputs[key]["not_modeled"] = nm
    outputs["urban_groundwater"]["unmet"] = _unmet(scen, runs, years)
    outputs["birds"]["riparian"] = scen[rep]["accounts"]["birds_riparian"].tolist()
    outputs["birds"]["riparian_bau"] = bau[rep]["accounts"]["birds_riparian"].tolist()
    acct = scen[rep]["accounts"]
    return {"years": years.tolist(), "climate_future": future, "megadrought": drought,
            "codes": codes, "representative_run": rep, "outputs": outputs,
            "accounts": {k: v.tolist() for k, v in acct.items()}}


def ticks(result: dict) -> list[dict]:
    """One dict of output records per year, for OSC."""
    out = []
    for t, y in enumerate(result["years"]):
        out.append({k: o["records"][t] for k, o in result["outputs"].items()} | {"year": y})
    return out
