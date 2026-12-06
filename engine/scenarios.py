"""Scenario tokens — one click loads a bundle of lever changes and runs it.

A scenario (one row of EoD_Scenarios.xlsx) is data in ``scenarios.json``:
lever values at full strength, measured against business-as-usual.  This
module turns the selected scenarios into a year-by-year schedule that ramps
linearly to full strength over ``ramp_years`` and then holds, runs the
stock-and-flow engine on the local tier, and returns the scenario and BAU
trajectories for every output.

    from engine.scenarios import run
    result = run(["P-1"], climate_future="hold")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from engine.models import MODEL_IDS
from engine.stock_flow import START_YEAR, StockFlowEngine

SCENARIOS_PATH = Path(__file__).with_name("scenarios.json")
TIER = "local"
AF_PER_MGD_YR = 1120.0
LEVERS = (
    "population", "impervious_acres", "irrigation_mgd", "municipal_mgd", "recharge_mgd",
    "hold_population",
)
CLIMATE_FUTURES = ("hold", "observed_trend", "hot_dry")
BASELINE_CLIMATE = "hold"

# Display metadata per output.  ``better`` says which direction is an
# improvement.  ``wastewater_fed`` marks outputs whose gain can come from
# treated effluent: a gain that disappears once effluent is removed is not
# counted as an improvement (decision L5, 2026-11-24).
OUTPUTS: dict[str, dict[str, Any]] = {
    "groundwater": {"label": "Groundwater depth", "better": "lower", "wastewater_fed": False},
    "surface_water": {"label": "River flow", "better": "higher", "wastewater_fed": True},
    "ndvi": {"label": "Greenness (NDVI)", "better": "higher", "wastewater_fed": False},
    "wildfire": {"label": "Wildfire risk", "better": "lower", "wastewater_fed": False},
    "wildlife": {"label": "Wildlife abundance", "better": "higher", "wastewater_fed": True},
    "grace": {"label": "Water storage (GRACE)", "better": "higher", "wastewater_fed": False},
}

# A difference smaller than this share of an output's display range is too
# small to see on its card, and counts as unchanged.
UNCHANGED_SHARE = 0.01


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{parts[0]} and {parts[1]}"


def _river_note(src: dict[str, float], thr: float, wastewater_only: bool) -> str | None:
    """Why the river moved, from the run's own attribution (largest first)."""
    total = sum(src.values())
    if abs(total) < thr:
        return None
    up = total > 0
    words = {
        "wastewater": ("treated wastewater from the added people", "less treated wastewater"),
        "runoff": ("storm runoff off new pavement", "less storm runoff from pavement"),
        "pumping": ("less pumping drawing water out of the streams", "more pumping drawing water out of the streams"),
        "climate": ("a wetter climate", "a drier climate"),
    }
    parts = sorted(
        ((abs(v), k) for k, v in src.items() if abs(v) >= thr and (v > 0) == up),
        reverse=True,
    )[:2]
    if not parts:
        return None
    text = ("Rises because of " if up else "Falls because of ") + _join(
        [words[k][0 if up else 1] for _, k in parts])
    against = max(
        ((abs(v), k) for k, v in src.items() if abs(v) >= thr and (v > 0) != up),
        default=None,
    )
    if against:
        text += f", despite {words[against[1]][1 if up else 0]}"
    text += "."
    if wastewater_only:
        text += " Wastewater isn't counted as better."
    return text


def _notes(outputs: dict[str, Any], levers: dict[str, float], river_src: dict[str, float],
           climate_future: str, region_acres: float) -> None:
    """Attach a short note to each card whose result is not what you would
    first expect.  Mutates *outputs*."""
    def span(k):
        return outputs[k]["display_max"] - outputs[k]["display_min"]

    def visible(k, v):
        return abs(v) >= UNCHANGED_SHARE * span(k)

    river = outputs["surface_water"]
    river_note = _river_note(river_src, UNCHANGED_SHARE * span("surface_water"),
                             river["final"]["wastewater_gain"])
    river["note"] = river_note

    wildlife = outputs["wildlife"]
    human_river = sum(v for k, v in river_src.items() if k != "climate")
    if visible("wildlife", wildlife["final"]["diff"]) and visible("surface_water", human_river):
        wildlife["note"] = "Birds follow river flow in this model, so they move with the river."
        if wildlife["final"]["wastewater_gain"]:
            wildlife["note"] += " That gain is wastewater, so not counted as better."

    ndvi = outputs["ndvi"]
    if levers["irrigation_mgd"] < 0 and ndvi["final"]["diff"] < 0 and visible("ndvi", ndvi["final"]["diff"]):
        ndvi["note"] = "Irrigated farms and turf read greener than desert, so retiring them lowers greenness."
    elif levers["impervious_acres"] > 0 and ndvi["final"]["verdict"] == "same":
        pct = levers["impervious_acres"] / region_acres * 100
        ndvi["note"] = (f"New pavement covers {pct:.1f}% of the basin, too little to shift its "
                        "average greenness; the basin's own record agrees.")

    gw, grace = outputs["groundwater"], outputs["grace"]
    if gw["final"]["verdict"] != "same" and grace["final"]["verdict"] == "same":
        grace["note"] = "The satellite averages a far larger area than the basin, so it moves less than the wells."

    fire = outputs["wildfire"]
    if climate_future != BASELINE_CLIMATE and visible("wildfire", fire["final"]["diff"]):
        fire["note"] = "Responds to climate only: this change is the climate future, not land use."
    else:
        fire["note"] = "Responds to climate only; land use does not change it."


def verdict(key: str, diff: float, span: float) -> str:
    """'better', 'worse' or 'same' for one scenario-minus-BAU difference."""
    if abs(diff) < UNCHANGED_SHARE * span:
        return "same"
    improves = diff < 0 if OUTPUTS[key]["better"] == "lower" else diff > 0
    return "better" if improves else "worse"

_engine: StockFlowEngine | None = None


def engine() -> StockFlowEngine:
    global _engine
    if _engine is None:
        _engine = StockFlowEngine(tier=TIER)
    return _engine


def load() -> dict[str, Any]:
    return json.loads(SCENARIOS_PATH.read_text())


def scenario_list() -> list[dict[str, Any]]:
    """Public description of every scenario, for the page."""
    return [
        {k: s[k] for k in ("code", "type", "vibe", "title", "description")}
        for s in load()["scenarios"]
    ]


def _full_strength(codes: list[str]) -> dict[str, float]:
    """Sum the levers of the selected scenarios."""
    by_code = {s["code"]: s for s in load()["scenarios"]}
    unknown = [c for c in codes if c not in by_code]
    if unknown:
        raise ValueError(f"unknown scenario code(s): {', '.join(unknown)}")
    types = [by_code[c]["type"] for c in codes]
    if len(set(types)) != len(types):
        raise ValueError("at most one scenario of each type can run together")
    total = {lever: 0.0 for lever in LEVERS}
    for code in codes:
        for lever, value in by_code[code]["levers"].items():
            if lever not in total:
                raise ValueError(f"{code}: unknown lever {lever!r}")
            total[lever] += float(value)
    return total


def _to_engine_units(levers: dict[str, float], eng: StockFlowEngine) -> dict[str, float]:
    """Convert lever values to the engine's control overlays."""
    per_unit = eng.structural.pumping_per_unit
    region_acres = eng.structural.c["region_acres"]
    irrigation_mgd_per_pct = per_unit["irrigation_total_withdrawal_mgd"]
    municipal_mgd_per_pct = per_unit["public_supply_groundwater_mgd"]
    municipal = levers["municipal_mgd"] - levers["recharge_mgd"]
    return {
        "_token_population": levers["population"],
        "_token_impervious_pp": levers["impervious_acres"] / region_acres * 100.0,
        "_token_irrigation": levers["irrigation_mgd"] / irrigation_mgd_per_pct,
        "public_supply_groundwater_mgd": municipal / municipal_mgd_per_pct,
    }


def _bau_growth_through(eng: StockFlowEngine, year_index: int) -> float:
    """People business-as-usual has added by the step for *year_index*."""
    return sum(
        eng._population_bau_growth(START_YEAR + i) for i in range(max(0, year_index))
    )


def make_schedule(codes: list[str], ramp_years: int | None = None) -> Callable[[int], dict[str, float]]:
    """Year-indexed overlays: linear ramp to full strength at *ramp_years*, then hold.

    ``hold_population`` is not ramped: it cancels business-as-usual growth
    exactly, year by year, so population stays at today's level.
    """
    cfg = load()
    ramp = ramp_years if ramp_years is not None else cfg["ramp_years"]
    eng = engine()
    levers = _full_strength(codes)
    hold = levers["hold_population"] > 0
    full = _to_engine_units(levers, eng)

    def schedule(year_index: int) -> dict[str, float]:
        frac = min(1.0, max(0.0, year_index / ramp))
        out = {k: v * frac for k, v in full.items()}
        if hold:
            out["_token_population"] -= _bau_growth_through(eng, year_index)
        return out

    return schedule


def run(
    codes: list[str],
    climate_future: str = "hold",
    horizon_years: int | None = None,
    seed: int = 42,
    ensemble_n: int = 0,
) -> dict[str, Any]:
    """Run the selected scenarios against business-as-usual."""
    if climate_future not in CLIMATE_FUTURES:
        raise ValueError(f"climate_future must be one of {CLIMATE_FUTURES}")
    cfg = load()
    horizon = horizon_years or cfg["horizon_years"]
    eng = engine()
    schedule = make_schedule(codes) if codes else None
    # The scenario runs under the chosen climate future.  The baseline it is
    # compared with is always business as usual under the STEADY climate, with
    # the same weather draws, so choosing a hotter, drier future shows up in
    # the difference and the colours (2026-11-24: comparing against BAU under
    # the same climate cancelled the climate out).
    traj = eng.simulate(
        horizon_years=horizon, climate_future=climate_future, seed=seed,
        ensemble_n=ensemble_n, schedule=schedule,
    )
    ref = eng.simulate(horizon_years=horizon, climate_future=BASELINE_CLIMATE, seed=seed)

    # The same pair with treated effluent switched off, to tell a real river
    # gain from one that is only wastewater (decision L5).
    c = eng.structural.c
    saved = c["effluent_return_fraction"]
    c["effluent_return_fraction"] = 0.0
    try:
        dry = eng.simulate(
            horizon_years=horizon, climate_future=climate_future, seed=seed,
            schedule=schedule,
        )
        dry_ref = eng.simulate(
            horizon_years=horizon, climate_future=BASELINE_CLIMATE, seed=seed,
        )
    finally:
        c["effluent_return_fraction"] = saved

    # And with pavement shedding no more rain than desert, to find the share
    # of a river change that is storm runoff off new pavement.
    saved_rc = c["runoff_coefficient_impervious"]
    c["runoff_coefficient_impervious"] = c["runoff_coefficient_natural"]
    try:
        no_runoff = eng.simulate(
            horizon_years=horizon, climate_future=climate_future, seed=seed,
            schedule=schedule,
        )
        no_runoff_ref = eng.simulate(
            horizon_years=horizon, climate_future=BASELINE_CLIMATE, seed=seed,
        )
    finally:
        c["runoff_coefficient_impervious"] = saved_rc

    # River change in the last year, split by source: wastewater, pavement
    # runoff, climate (BAU under the chosen climate vs steady), and the rest,
    # which is pumping taking more or less water out of the streams.
    k = "surface_water"
    full = traj[-1][k]["value"] - ref[-1][k]["value"]
    river_src = {
        "wastewater": full - (dry[-1][k]["value"] - dry_ref[-1][k]["value"]),
        "runoff": full - (no_runoff[-1][k]["value"] - no_runoff_ref[-1][k]["value"]),
        "climate": traj[-1][k]["bau_value"] - ref[-1][k]["value"],
    }
    river_src["pumping"] = full - sum(river_src.values())

    stats = eng.output_stats
    outputs: dict[str, Any] = {}
    for key in OUTPUTS:
        scen = [y[key]["value"] for y in traj]
        bau = [y[key]["value"] for y in ref]
        stock = stats[key].get("stock", {})
        lo = stock.get("stock_display_min", stats[key]["min"])
        hi = stock.get("stock_display_max", stats[key]["max"])
        verdicts = [verdict(key, s_ - b_, hi - lo) for s_, b_ in zip(scen, bau)]
        wastewater = [False] * len(verdicts)
        if OUTPUTS[key]["wastewater_fed"]:
            for i, (y, r) in enumerate(zip(dry, dry_ref)):
                without = verdict(key, y[key]["value"] - r[key]["value"], hi - lo)
                if verdicts[i] == "better" and without != "better":
                    verdicts[i] = "same"
                    wastewater[i] = True
        entry: dict[str, Any] = {
            "label": OUTPUTS[key]["label"],
            "better": OUTPUTS[key]["better"],
            "unit": stock.get("stock_unit", ""),
            "display_min": lo,
            "display_max": hi,
            "scenario": scen,
            "bau": bau,
            "verdicts": verdicts,
            "final": {
                "scenario": scen[-1], "bau": bau[-1], "diff": scen[-1] - bau[-1],
                "verdict": verdicts[-1],
                "wastewater_gain": wastewater[-1],
            },
            "note": None,
        }
        if ensemble_n > 0:
            entry["band_low"] = [y[key]["band_low"] for y in traj]
            entry["band_high"] = [y[key]["band_high"] for y in traj]
        outputs[key] = entry
    assert set(outputs) == set(MODEL_IDS)
    levers = _full_strength(codes) if codes else {lever: 0.0 for lever in LEVERS}
    _notes(outputs, levers, river_src, climate_future, c["region_acres"])
    return {
        "codes": codes,
        "climate_future": climate_future,
        "baseline": "business as usual, steady climate",
        "years": [START_YEAR + i + 1 for i in range(horizon)],
        "outputs": outputs,
        "leaves_out": cfg.get("leaves_out", []),
    }
