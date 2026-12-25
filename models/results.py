"""One year of one combination in, its results out: the change from today's conditions held fixed.

A result holds a number only when a rule for it is recorded as passed in tests.toml.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from models.rules import passed

RESULTS = {
    "groundwater": "Water table near the wells where the city pumps groundwater, feet",
    "river_water": "Treated wastewater in the Santa Cruz River, change in acre feet a year",
    "river_june_miles": "Miles of the Santa Cruz River flowing in June",
    "wildlife": "Desert bird species at a typical spot, percent change",
    "wildfire": "Fires of 10 acres or more a year in town and within 20 km, percent change",
}
STATUSES = ("number", "direction only")
DIRECTIONS = ("up", "down", "no change", "unclear")

STORM_WATER = ("Treated wastewater only. Storm water would go {} with the rain, but both rules for how much "
               "failed their tests, so it is not in the number.")
NO_STORM_CHANGE = "Treated wastewater only. Storm water stays at its measured average."
GROUND_TOO_LITTLE = 0.05  # share of today's city pumping. Our choice
GROUNDWATER = ("From pumping at the city's own wells, golf courses that stop pumping, and river water put underground at "
               "Pima Mine Road, added up since 2026. Avra Valley and farms are not counted. The state's model showed a 20.7 foot rise where "
               "28.6 was measured, so there is no number.")
JUNE = ("Follows the wastewater in the river. The rule for miles failed its tests: the riverbed soaked up "
        "anywhere from 23 to 52 cubic feet per second, with no pattern that held.")
FIRE = "From the rain of the winter and the summer before."
FIRE_HOMES = (" New homes would push it up. By how much is not in the number, because adding homes did not "
              "improve the rule.")
FIRE_HOMES_ONLY = ("New homes bring more people who can start fires. Adding homes did not improve the rule, "
                   "so there is no number.")
BIRDS = ("From paving, over today's town, the desert that any choice builds on and the farms that retire. "
         "The rule passed between places but failed over time. River birds, mammals and reptiles are not in it.")


class Range(NamedTuple):
    low: float
    middle: float
    high: float


@dataclass(frozen=True)
class Result:
    direction: str
    status: str
    reason: str
    low: float | None = None
    middle: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class Case:
    """What the results need from one year of one case."""

    ground_added: float  # acre feet a year near the city since 2026, on average, against today
    home_water_added: float  # acre feet, against today
    recycled_water_taken: float  # acre feet that no longer reach the river
    winter_rain: float  # percent change from today
    summer_rain_before: float
    homes_added: bool
    paved: Sequence[tuple[float, float]]  # acres, and percent of them paved
    amounts: Mapping[str, float]


def summarize(cases: Sequence[Case]) -> dict[str, Result]:
    """The results of one year, from its easy, middle and hard case."""
    middle = cases[1]
    river = _ends([_wastewater(c) for c in cases])
    rain = middle.summer_rain_before + middle.winter_rain
    storm = NO_STORM_CHANGE if not rain else STORM_WATER.format("up" if rain > 0 else "down")
    fires = _fires(middle.winter_rain, middle.summer_rain_before)
    if middle.homes_added and fires.middle == 0:
        wildfire = Result("up", "direction only", FIRE_HOMES_ONLY)
    else:
        wildfire = _number("wildfire", fires, FIRE + (FIRE_HOMES if middle.homes_added else ""))
    water_table = _ends([_groundwater(c) for c in cases])
    return {
        "groundwater": Result(_direction(water_table), "direction only", GROUNDWATER),
        "river_water": _number("river_water", river, storm),
        "river_june_miles": Result(_direction(river), "direction only", JUNE),
        "wildlife": _number("wildlife", _ends([_birds(c) for c in cases]), BIRDS),
        "wildfire": wildfire,
    }


def _number(name: str, r: Range, reason: str) -> Result:
    if not passed(name):
        raise ValueError(f"{name}: no rule for it has passed a test, so it cannot be a number")
    return Result(_direction(r), "number", reason, *r)


def _ends(values: Sequence[float]) -> Range:
    return Range(min(values), values[1], max(values))


def _direction(r: Range) -> str:
    if r.low == r.high == 0:
        return "no change"
    if r.low < 0 < r.high:
        return "unclear"
    return "up" if r.high > 0 else "down"


def _groundwater(c: Case) -> float:
    """Water added to the ground near the city since 2026, or zero when it is too little to call."""
    too_little = GROUND_TOO_LITTLE * c.amounts["city_groundwater_today"]
    return c.ground_added if abs(c.ground_added) >= too_little else 0.0


def _wastewater(c: Case) -> float:
    """Acre feet a year. Releases downtown are not here: they move water along the river and add none."""
    share = c.amounts["wastewater_share"] * c.amounts["wastewater_to_river"]
    return c.home_water_added * share - c.recycled_water_taken


def _birds(c: Case) -> float:
    a = c.amounts
    new_land = a["people_large_growth"] / 1000 * a["acres_spread_out"] + a["business_acres"]
    area = a["town_acres"] + new_land + a["farm_acres_retired"]
    kept = 1 - a["birds_lost_to_paving"]
    return 100 * sum(acres * (kept ** (paving / 10) - 1) for acres, paving in c.paved) / area


@lru_cache
def _fire_rule() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rule = json.loads(Path(__file__).with_name("wildfire_rule.json").read_text())
    return (np.array(rule["winter_mm"]), np.array(rule["summer_before_mm"]),
            np.array([rule["fit"], *rule["draws"]]).T)


@lru_cache(maxsize=None)
def _fires(winter: float, summer_before: float) -> Range:
    """Percent change in fires when each year from 1992 to 2024 has its rain changed this much."""
    if winter == summer_before == 0:
        return Range(0.0, 0.0, 0.0)
    winter_mm, summer_mm, (level, by_winter, by_summer) = _fire_rule()

    def fires(w: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.exp(level + by_winter * (w[:, None] - 150) / 50 + by_summer * (s[:, None] - 150) / 50).mean(0)

    change = 100 * (fires(winter_mm * (1 + winter / 100), summer_mm * (1 + summer_before / 100))
                    / fires(winter_mm, summer_mm) - 1)
    low, high = np.percentile(change[1:], [2.5, 97.5])
    return Range(float(low), float(change[0]), float(high))
