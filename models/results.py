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
    "greenness": "Summer greenness from satellites (NDVI) over one fixed area, percent change",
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
               "Pima Mine Road, added up since 2026. Avra Valley and farms are not counted. The state's model showed "
               "a 20.7 foot rise where 28.6 was measured, so there is no number.")
JUNE = ("Follows the wastewater in the river. The rule for miles failed its tests: the riverbed soaked up "
        "anywhere from 23 to 52 cubic feet per second, with no pattern that held.")
FIRE = "From the rain of the winter and the summer before."
FIRE_HOMES = (" New homes would push it up. By how much is not in the number, because adding homes did not "
              "improve the rule.")
FIRE_HOMES_ONLY = ("New homes bring more people who can start fires. Adding homes did not improve the rule, "
                   "so there is no number.")
GREEN = ("Over today's town, the desert that any choice builds on and the farms that retire. From rain, building, "
         "farms, golf and rain basins. Heat is not in it.")
GREEN_RELEASES = " More water released downtown would add a little, but how much failed its test."
GREEN_PRICE = " A higher price for water may brown some yards. There is no rule for how much."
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
    summer_rain: float
    homes_added: bool
    built_on_desert: Sequence[tuple[float, float]]  # acres, and change in greenness against the desert
    farm_acres: tuple[float, float]  # retired, and the part of them built on
    golf_acres: tuple[float, float]
    basin_acres: float
    release_added: float
    price_cut: float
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
        "greenness": _green_result(cases),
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


def _new_land_outside_town(a: Mapping[str, float]) -> float:
    """Acres of desert outside town that some combination builds on. The rest of the new land is inside it."""
    most = a["people_large_growth"] / 1000 * a["acres_spread_out"] + a["business_acres"]
    return most - a["new_land_in_town"]


def _green_result(cases: Sequence[Case]) -> Result:
    middle = cases[1]
    change = _ends([_greenness(c) for c in cases])
    reason = (GREEN + (GREEN_RELEASES if middle.release_added else "")
              + (GREEN_PRICE if middle.price_cut else ""))
    if change.low == change.high == 0 and (middle.release_added or middle.price_cut):
        return Result("up" if middle.release_added else "down", "direction only", reason)
    return _number("greenness", change, reason)


def _greenness(c: Case) -> float:
    """Percent change in the average greenness of the fixed area."""
    a = c.amounts
    town_rain, desert_rain = (
        (a[f"green_rain_{land}_summer"] * c.summer_rain + a[f"green_rain_{land}_winter"] * c.winter_rain) / 100
        for land in ("town", "desert"))
    desert = a["green_desert"]
    outside = _new_land_outside_town(a)
    today = a["town_acres"] * a["green_town"] + outside * desert + a["farm_acres_retired"] * a["green_farm"]

    built = sum(acres for acres, _ in c.built_on_desert)
    lost_to_building = sum(acres * desert * effect for acres, effect in c.built_on_desert)
    # New land fills inside and outside town alike, and built land follows rain as the town does.
    outside_share = outside / (outside + a["new_land_in_town"])
    change = lost_to_building + a["town_acres"] * a["green_town"] * town_rain
    change += (outside - built * outside_share) * desert * desert_rain
    change += (built * desert + lost_to_building) * outside_share * town_rain

    industry = desert * (1 + a["green_building_business"]) * (1 + town_rain)
    scrub = a["green_old_farm"] * (1 + desert_rain)
    for (retired, rebuilt), before in ((c.farm_acres, a["green_farm"]), (c.golf_acres, a["green_golf"])):
        change += rebuilt * industry + (retired - rebuilt) * scrub - retired * before
    change += c.basin_acres * a["basin_plants"] * a["green_full_cover"]
    return 100 * change / today


def _birds(c: Case) -> float:
    a = c.amounts
    area = a["town_acres"] + _new_land_outside_town(a) + a["farm_acres_retired"]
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
