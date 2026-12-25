"""One year of one combination in, its results out: the change from today's conditions held fixed.

Every result has a value and a range. Its status is the lowest grade in tests.toml of the rules it uses: strong, likely,
or estimate when one of them is not supported or was never tested.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from models.rules import grade

RESULTS = {
    "groundwater": "Water table near the wells where the city pumps groundwater, change in feet",
    "river_water": "Treated wastewater and storm water in the Santa Cruz River and its washes, change in acre feet a year",
    "river_june_miles": "Miles of the Santa Cruz River flowing in June, change in miles",
    "greenness": "Summer greenness from satellites (NDVI) over one fixed area, percent change",
    "wildlife": "Native bird species of all kinds at a typical spot, percent change",
    "desert_birds": "Desert bird species at a typical spot, percent change",
    "wildfire": "Fires of 10 acres or more a year in town and within 20 km, percent change",
    "large_fires": "Fires of 1,000 acres or more a year within 100 km, nearly all in the mountains and open country more "
                   "than 20 km from town, percent change",
}
ACRE_FEET_A_YEAR = 723.97  # of one cubic foot per second
FIRE_RULE_FILE = Path(__file__).with_name("wildfire_rule.json")
# The amounts with a range that each result depends on
UNCERTAIN_RIVER = ("people_ordinary_growth", "price_cut_in_home_use", "wastewater_share")
UNCERTAIN_JUNE = ("june_miles_per_flow",)
UNCERTAIN_FIRE = ("people_ordinary_growth", "fires_per_1000_acres")
CHANGES_YEARS = ("city_wells_follow_demand", "city_wells_deliver")  # changes the totals and not the plan
LEVEL_ONLY = ("ground_answer_size", "recharge_rain", "wastewater_soaks_near", "wastewater_share", "basin_soaking",
              "basin_soaked_anyway")
UNCERTAIN_GROUND = ("people_ordinary_growth", "price_cut_in_home_use", *CHANGES_YEARS, *LEVEL_ONLY)
UNCERTAIN_STORM = ("storm_rain_summer", "storm_rain_winter")
UNCERTAIN_GREEN: tuple[str, ...] = (
    "people_ordinary_growth", "green_building_spread_out", "green_building_compact", "green_building_business",
    "green_rain_town_summer", "green_rain_town_winter", "green_rain_desert_summer", "green_rain_desert_winter",
    "basin_plants", "green_full_cover", "price_cut_in_home_use", "release_greening", "green_paved")
UNCERTAIN_BIRDS = ("natives_lost_to_paving", "natives_greenness", *UNCERTAIN_GREEN)
UNCERTAIN_DESERT_BIRDS = ("birds_lost_to_paving", "birds_rain", "birds_greenness", *UNCERTAIN_GREEN)
UNCERTAIN = tuple(dict.fromkeys(
    UNCERTAIN_RIVER + UNCERTAIN_GROUND + UNCERTAIN_JUNE + UNCERTAIN_FIRE + UNCERTAIN_STORM + UNCERTAIN_BIRDS
    + UNCERTAIN_DESERT_BIRDS + UNCERTAIN_GREEN + ("river_birds_release",)))
STATUSES = ("strong", "likely", "estimate")  # best first
DIRECTIONS = ("up", "down", "no change")

ESTIMATE = " An estimate: {}"
NOT_IN_RULE = "No change expected, because nothing in these choices is in the rule. That was not tested. "
RIVER = "From treated wastewater, and from storm water that follows the rain of each season."
RIVER_BASINS = ESTIMATE.format("the basins would also keep some storm water out of the washes. How much is not known, so "
                               "it is left out.")
RIVER_BUSINESS = ESTIMATE.format("water used by new businesses is taken to reach the river as home water does.")
WELLS_RUN_SHORT = (" In the state's model the city's wells deliver only about half of any extra pumping, so the rest is "
                   "taken from Avra Valley.")
GROUNDWATER = ("From how the state's model of the Tucson basin answers changes in pumping by the city, farms and golf, in "
               "water stored at Pima Mine Road, in wastewater and water released downtown, and in recharge from rain. "
               "That model got the direction right in 82 percent of cases near the river from 2011 to 2021. The feet are "
               "much less certain than the direction.")
BASINS_SOAK = ESTIMATE.format("the water soaking in from rain basins is worked out from daily rain. It has not been "
                              "measured.")
JUNE = ("From the wastewater in the river and water released downtown."
        + ESTIMATE.format("the riverbed soaked up anywhere from 23 to 52 cubic feet per second, with no pattern that held."))
FIRE = "From the rain of the winter and the summer before, and land that can no longer burn or now can."
FIRE_LAND = ESTIMATE.format("the rule for homes and land did not beat its test.")
GREEN = ("Over today's town, the desert that any choice builds on and the farms that retire. From rain, building, "
         "farms, golf, rain basins, watering and the strip along the river releases. Heat is not in it.")
GREEN_SPACE = ESTIMATE.format("the greenness of pavement is read off a line through places at most 80 percent paved.")
GREEN_ESTIMATE = ESTIMATE.format("the effect of releases failed its test, and less watering is counted as less rain.")
BIRDS = ("All native species at a typical spot, from paving and greenness. The rule compares places and explains only a "
         "small part of the differences between them. Mammals and reptiles are not in it.")
DESERT_BIRDS = ("Desert species at a typical spot, from paving, greenness and rain. The rule for paving and greenness is "
                "strong between places and only likely over time.")
LARGE_FIRES = ("From heat alone. The range covers the rule and not the differences between climate models. Rain, plants "
               "and firefighting are not in it.")
BIRDS_GREEN = ESTIMATE.format("it uses the greenness result, which is an estimate here.")
FARMS = ESTIMATE.format("land that changed is compared with other land seen today. No farm or golf course was followed as "
                        "it closed.")
BIRDS_RAIN = ESTIMATE.format("rain did not predict the species counted in years held back.")


class Range(NamedTuple):
    low: float
    middle: float
    high: float


@dataclass(frozen=True)
class Result:
    direction: str  # of the middle value
    status: str
    reason: str
    low: float
    middle: float
    high: float

    @property
    def sure(self) -> bool:
        """Whether the whole range points the same way. A zero is never sure, because no test has checked it."""
        return self.low > 0 or self.high < 0


class NearWells(NamedTuple):
    """One year of what moves the water level near the city wells: acre feet against today, and rain in percent."""

    pumped_less: float
    golf: float
    released: float
    pima_mine_road: float
    farms: float
    avra_pumped: float
    summer_rain: float
    winter_rain: float


@dataclass(frozen=True)
class Case:
    """What the results need from one year of one case."""

    level: float  # feet, against today
    near_wells: NearWells
    home_water_added: float  # acre feet, against today
    business_water_added: float
    recycled_water_taken: float  # acre feet that no longer reach the river
    winter_rain: float  # percent change from today
    summer_rain_before: float
    summer_rain: float
    built_on_desert: Sequence[tuple[float, float]]  # acres, and change in greenness against the desert
    farm_acres: tuple[float, float]  # retired, and the part of them built on
    golf_acres: tuple[float, float]
    basin_acres: float
    green_space_acres: float
    large_fires: Range
    release_added: float
    price_cut: float
    water_saved_by_price: float  # acre feet a year
    paved: Sequence[tuple[float, float]]  # acres, and percent of them paved
    amounts: Mapping[str, float]


Moved = Mapping[str, tuple[Case, Case]]


def summarize(cases: Sequence[Case], moved: Moved) -> dict[str, Result]:
    """The results of one year.

    Cases are the easy, middle and hard case. Moved holds the middle case with one uncertain amount at a time at its
    low and its high value, which gives the ranges.
    """
    middle = cases[1]

    def result(rule: Callable[[Case], float], names: Sequence[str], rules: Sequence[str], reason: str,
               untested: str = "") -> Result:
        return make_result(rules, spread(rule, middle, moved, names), reason, untested)

    rain = bool(middle.summer_rain or middle.winter_rain)
    retired = middle.farm_acres[0] > 0
    estimated_green = ((GREEN_ESTIMATE if middle.release_added or middle.price_cut else "") + FARMS * retired
                       + GREEN_SPACE * (middle.green_space_acres > 0))
    fires = spread(_fire_land, middle, moved, UNCERTAIN_FIRE)
    results = {
        "groundwater": result(lambda c: c.level, UNCERTAIN_GROUND, _ground_rules(middle),
                              GROUNDWATER + WELLS_RUN_SHORT * (middle.near_wells.pumped_less < 0),
                              BASINS_SOAK if middle.basin_acres else ""),
        "river_water": result(lambda c: wastewater(c) + _storm_water(c), UNCERTAIN_RIVER + UNCERTAIN_STORM,
                              ["wastewater"] + ["storm_water"] * rain + ["water_price"] * (middle.price_cut > 0), RIVER,
                              RIVER_BUSINESS * (middle.business_water_added > 0) + RIVER_BASINS * (middle.basin_acres > 0)),
        "river_june_miles": result(_june_miles, UNCERTAIN_RIVER + UNCERTAIN_JUNE, [], JUNE, " "),
        "greenness": result(_greenness, UNCERTAIN_GREEN, _green_rules(middle), GREEN,
                            estimated_green),
        "wildlife": result(_birds, UNCERTAIN_BIRDS, ["natives_paving", *_green_rules(middle)], BIRDS,
                           BIRDS_GREEN if estimated_green else ""),
        "desert_birds": result(_desert_birds, UNCERTAIN_DESERT_BIRDS, ["birds_paving", *_green_rules(middle)], DESERT_BIRDS,
                               BIRDS_RAIN if rain else BIRDS_GREEN if estimated_green else ""),
        "wildfire": make_result(["fires_rain"],
                                _with_land(_fires(middle.winter_rain, middle.summer_rain_before), fires), FIRE,
                                FIRE_LAND if fires.middle else ""),
        "large_fires": make_result(["large_fires"], middle.large_fires, LARGE_FIRES),
    }
    return {name: _explain_zero(r) for name, r in results.items()}


def make_result(rules: Sequence[str], r: Range, reason: str, untested: str = "") -> Result:
    """The lowest grade of the rules behind it, or an estimate where anything untested was added."""
    grades = {rule: grade(rule) for rule in rules}
    failed = [rule for rule, g in grades.items() if g == "not supported"]
    if failed:
        reason += f" An estimate: records do not support a rule it uses: {', '.join(failed)}."
    status = "estimate" if failed or untested or not rules else "likely" if "likely" in grades.values() else "strong"
    return Result(_direction(r), status, reason + untested, *r)


def _explain_zero(r: Result) -> Result:
    """No change can mean that the rule leaves these choices out, which no test has checked."""
    if r.low or r.middle or r.high:
        return r
    return replace(r, status="estimate", reason=NOT_IN_RULE + r.reason)


def spread(rule: Callable[[Case], float], middle: Case, moved: Moved, names: Sequence[str]) -> Range:
    """The middle value, and a range from moving each uncertain amount on its own.

    The moves are combined as the square root of the sum of squares, which treats the amounts as independent.
    """
    value = rule(middle)
    down = up = 0.0
    for name in names:
        if name in moved:
            changes = [rule(case) - value for case in moved[name]]
            down += min(0.0, *changes) ** 2
            up += max(0.0, *changes) ** 2
    return Range(value - math.sqrt(down), value, value + math.sqrt(up))


def _direction(r: Range) -> str:
    return "no change" if r.middle == 0 else "up" if r.middle > 0 else "down"


def _june_miles(c: Case) -> float:
    return (wastewater(c) + c.release_added) / ACRE_FEET_A_YEAR * c.amounts["june_miles_per_flow"]


def _fire_land(c: Case) -> float:
    """Percent change in large fires from land that burns: homes and business take it, retired farms and golf add it."""
    acres = c.farm_acres[0] - c.farm_acres[1] + c.golf_acres[0] - c.golf_acres[1]
    acres -= sum(built for built, _ in c.built_on_desert)
    return acres / 1000 * c.amounts["fires_per_1000_acres"]


def _with_land(rain: Range, land: Range) -> Range:
    """Both effects on fires together, taken as independent."""
    def both(a: float, b: float) -> float:
        return 100 * ((1 + a / 100) * (1 + b / 100) - 1)
    middle = both(rain.middle, land.middle)
    down = math.hypot(middle - both(rain.low, land.middle), middle - both(rain.middle, land.low))
    up = math.hypot(both(rain.high, land.middle) - middle, both(rain.middle, land.high) - middle)
    return Range(middle - down, middle, middle + up)


def wastewater(c: Case) -> float:
    """Acre feet a year. Releases downtown are not here: they move water along the river and add none."""
    share = c.amounts["wastewater_share"] * c.amounts["wastewater_to_river"]
    return (c.home_water_added + c.business_water_added) * share - c.recycled_water_taken


def _storm_water(c: Case) -> float:
    """Acre feet a year. Flow changes by a power of the season's rain."""
    a = c.amounts
    return sum(a[f"storm_water_{season}"] * ((1 + rain / 100) ** a[f"storm_rain_{season}"] - 1)
               for season, rain in (("summer", c.summer_rain), ("winter", c.winter_rain)))


def _new_land_outside_town(a: Mapping[str, float]) -> float:
    """Acres of desert outside town that some combination builds on. The rest of the new land is inside it."""
    most = a["people_large_growth"] / 1000 * a["acres_spread_out"] + max(a["business_acres"], a["data_center_acres"])
    return most - a["new_land_in_town"]


def _ground_rules(c: Case) -> list[str]:
    """The state's model, how rain becomes recharge, and how the city's pumping follows demand."""
    rain = bool(c.summer_rain or c.winter_rain)
    return ["groundwater_state_model"] + ["recharge_rain"] * rain + ["city_wells"] * bool(c.near_wells.pumped_less)


def _green_rules(c: Case) -> list[str]:
    rules = []
    if c.summer_rain or c.winter_rain:
        rules += ["greenness_rain_town", "greenness_rain_desert"]
    if any(acres for acres, _ in c.built_on_desert) or c.farm_acres[1] or c.golf_acres[1]:
        rules.append("greenness_building")
    if c.basin_acres:
        rules.append("basins")
    return rules


def rain_on_greenness(c: Case) -> tuple[float, float]:
    """Share of greenness gained from rain, on town land and on desert."""
    a = c.amounts
    town, desert = ((a[f"green_rain_{land}_summer"] * c.summer_rain + a[f"green_rain_{land}_winter"] * c.winter_rain) / 100
                    for land in ("town", "desert"))
    return town, desert


def _greenness(c: Case) -> float:
    """Percent change in the average greenness of the fixed area."""
    a = c.amounts
    town_rain, desert_rain = rain_on_greenness(c)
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
    # Desert plants in place of pavement
    change += c.green_space_acres * (desert * (1 + desert_rain) - a["green_paved"])
    if c.release_added:
        change += a["release_strip_acres"] * a["release_greening"]
    # A higher price cuts watering, which counts as that much less rain on the town.
    less_rain = c.water_saved_by_price / (a["town_acres"] * a["town_rain_feet"])
    change -= less_rain * (a["green_rain_town_summer"] + a["green_rain_town_winter"]) * a["town_acres"] * a["green_town"]
    return 100 * change / today


def _paving_on_birds(c: Case, lost: float) -> float:
    """Share of species gained over the fixed area, with this share lost for each 10 points more paving."""
    a = c.amounts
    area = a["town_acres"] + _new_land_outside_town(a) + a["farm_acres_retired"]
    change = sum(acres * ((1 - lost) ** (paving / 10) - 1) for acres, paving in c.paved)
    return (change + c.green_space_acres * (1 - (1 - lost) ** 10)) / area


def _birds(c: Case) -> float:
    a = c.amounts
    greener = _greenness(c) / 100 * a["green_town"]
    return 100 * ((1 + _paving_on_birds(c, a["natives_lost_to_paving"])) * natives_from_greenness(a, greener) - 1)


def natives_from_greenness(a: Mapping[str, float], greener: float) -> float:
    """Native species kept, as a share, when the greenness score changes this much."""
    return (1 + a["natives_greenness"]) ** (greener / 0.1)


def _desert_birds(c: Case) -> float:
    a = c.amounts
    paved = _paving_on_birds(c, a["birds_lost_to_paving"])
    rain = (c.summer_rain + c.winter_rain) / 2 * a["birds_rain"] / 100  # the seasons bring about the same rain
    greener = _greenness(c) / 100 * a["green_town"] / 0.1 * a["birds_greenness"]
    return 100 * ((1 + paved) * (1 + rain) * (1 + greener) - 1)


@lru_cache
def load_fire_rule(path: Path = FIRE_RULE_FILE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rain of the 33 years, and the rule's three numbers: the fit first, then every resampled fit."""
    rule = json.loads(path.read_text())
    winter, summer = np.array(rule["winter_mm"], float), np.array(rule["summer_before_mm"], float)
    fits = np.array([rule["fit"], *rule["draws"]], float).T
    if winter.shape != (33,) or summer.shape != (33,) or fits.shape[0] != 3 or fits.shape[1] < 1001 or not (
            np.isfinite(winter).all() and np.isfinite(summer).all() and np.isfinite(fits).all()
            and (winter > 0).all() and (summer > 0).all()):
        raise ValueError(f"the fire rule in {path} is incomplete or damaged")
    return winter, summer, fits


@lru_cache(maxsize=None)
def _fires(winter: float, summer_before: float) -> Range:
    """Percent change in fires when each year from 1992 to 2024 has its rain changed this much."""
    if winter == summer_before == 0:
        return Range(0.0, 0.0, 0.0)
    winter_mm, summer_mm, (level, by_winter, by_summer) = load_fire_rule()

    def fires(w: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.exp(level + by_winter * (w[:, None] - 150) / 50 + by_summer * (s[:, None] - 150) / 50).mean(0)

    change = 100 * (fires(winter_mm * (1 + winter / 100), summer_mm * (1 + summer_before / 100))
                    / fires(winter_mm, summer_mm) - 1)
    low, high = np.percentile(change[1:], [2.5, 97.5])
    return Range(float(low), float(change[0]), float(high))
