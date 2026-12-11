"""Scenarios as data: load them, check a combination, and ramp their levers in.

A scenario is one row of EoD_Scenarios.xlsx, stored in ``scenarios.json`` as
lever values at full strength, measured against business as usual. Its code
names its family: P (population growth), E (economic growth) or W (water
policy). A visitor may combine at most one scenario from each family.

Levers ramp in linearly over ``ramp_years`` and then hold. This module works
in the levers' own physical units (people, acres, million gallons a day, a
share of CAP water banked, a safe yield switch). engine.groundwater turns them
into recharge and pumping per zone and runs the budget.

    from engine import scenarios
    scenarios.check_combination(["P-1", "E-5"])
    schedule = scenarios.make_schedule(["P-1"])
    schedule(10)  # levers ten years in
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

SCENARIOS_PATH = Path(__file__).with_name("scenarios.json")
FAMILIES = {"P": "Population growth", "E": "Economic growth", "W": "Water policy"}
# The climate dial (README, "Climate"): the LOCA2 runs at the 10th, 50th and 90th
# percentile of 2050 to 2100 precipitation (ticket 09), each with or without the
# replayed drought decade.
CLIMATE_FUTURES = {"dry": 10, "middle": 50, "wet": 90}
LEVERS = (
    "population_core", "population_suburb", "gsi_outdoor_share", "gsi_existing_share", "heritage_release_mgd", "impervious_acres", "irrigation_mgd",
    "golf_desert_share", "golf_built_share",
    "built_sprawl_acres", "built_medium_acres", "built_high_acres", "depaved_acres",
    "municipal_mgd", "effluent_industry_mgd", "recharge_mgd", "hold_population", "cap_bank_share", "urban_safe_yield", "price_change",
)


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    return json.loads(SCENARIOS_PATH.read_text())


def family(code: str) -> str:
    """The family letter of a scenario code, e.g. ``"P"`` for ``"P-1"``."""
    letter = code.split("-", 1)[0]
    if letter not in FAMILIES:
        raise ValueError(f"{code!r}: family must be one of {', '.join(FAMILIES)}")
    return letter


def scenario_list() -> list[dict[str, Any]]:
    """Public description of every scenario, for the page."""
    return [
        {k: s[k] for k in ("code", "type", "vibe", "title", "description")}
        for s in load()["scenarios"]
    ]


def check_combination(codes: list[str]) -> None:
    """Raise ValueError unless *codes* are known and at most one per family."""
    by_code = {s["code"]: s for s in load()["scenarios"]}
    unknown = [c for c in codes if c not in by_code]
    if unknown:
        raise ValueError(f"unknown scenario code(s): {', '.join(unknown)}")
    families = [family(c) for c in codes]
    if len(set(families)) != len(families):
        raise ValueError("at most one scenario from each family can run together")


def full_strength(codes: list[str]) -> dict[str, float]:
    """Sum the selected scenarios' levers at full strength."""
    check_combination(codes)
    by_code = {s["code"]: s for s in load()["scenarios"]}
    total = {lever: 0.0 for lever in LEVERS}
    for code in codes:
        for lever, value in by_code[code]["levers"].items():
            if lever not in total:
                raise ValueError(f"{code}: unknown lever {lever!r}")
            total[lever] += float(value)
    return total


def ramp_fraction(year_index: int, ramp_years: int | None = None) -> float:
    """Share of full strength reached *year_index* years in: linear, then 1."""
    ramp = ramp_years if ramp_years is not None else load()["ramp_years"]
    return min(1.0, max(0.0, year_index / ramp))


def make_schedule(codes: list[str], ramp_years: int | None = None) -> Callable[[int], dict[str, float]]:
    """Year-indexed lever values in physical units.

    ``hold_population`` is a switch, not a quantity, so it is not ramped:
    the budget engine will cancel business-as-usual growth while it is set.
    """
    full = full_strength(codes)

    def schedule(year_index: int) -> dict[str, float]:
        frac = ramp_fraction(year_index, ramp_years)
        out = {k: v * frac for k, v in full.items() if k != "hold_population"}
        out["hold_population"] = full["hold_population"]
        return out

    return schedule
