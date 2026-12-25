"""One year of one combination in, its results out: the change from today's conditions held fixed.

Every result has a label. It has numbers only when there is evidence for them: every rule it needs did better than a
simple guess on records it had not seen, or it only adds up water. Without evidence it leans up or leans down for a
physical reason. Every assumed input that moves a result is named beside it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from models.rules import OUTCOMES, grade

RESULTS = {
    "cap_used": "Colorado River water the town drinks that year, change in acre feet",
    "stored": "Water the city has in storage at the end of the year, change in acre feet",
    "shortage": "Water needed that nothing supplies, acre feet a year",
    "groundwater": "Water table under the urban area more than 2 miles from the Santa Cruz and Rillito rivers, change in "
                   "feet",
    "river_water": "Treated wastewater and storm water in the Santa Cruz River and its washes, change in acre feet a year",
    "greenness": "Summer greenness from satellites (NDVI) over the town and the land around it that any choice builds on, "
                 "percent change",
    "desert_birds": "Desert bird species at a typical spot in that same area, percent change",
    "wildfire": "Fires of 10 acres or more a year in town and within 20 km, percent change",
    "large_fires": "Fires of 1,000 acres or more a year within 100 km, nearly all in the mountains and open country more "
                   "than 20 km from town, percent change",
}
LITTLE_CHANGE = {"cap_used": 1_000, "stored": 1_000, "shortage": 1_000, "groundwater": 5, "river_water": 1_000,
                 "greenness": 5, "desert_birds": 5, "river_birds": 5, "wildfire": 10, "large_fires": 10}
LABELS = ("up", "down", "leans up", "leans down", "little change", "not connected")
ADDS_UP, NO_NUMBER = "adds up water", "direction only"
EVIDENCE = (*OUTCOMES[:-1], ADDS_UP, NO_NUMBER)
FIRE_RULE_FILE = Path(__file__).with_name("wildfire_rule.json")

# The amounts with a range that each result depends on
PEOPLES_WATER = ("new_home_use_spread_out", "new_home_use_compact", "price_cut_in_home_use")
CHANGES_YEARS = ("city_wells_follow_demand", "city_wells_deliver", "people_today", "other_use", "storage_limit",
                 "stored_today", "pima_mine_road_share")  # changes the totals and not the plan
LEVEL_ONLY = ("ground_answer_size", "recharge_rain", "wastewater_soaks_near", "wastewater_share", "wastewater_to_river",
              "business_wastewater_share", "basin_soaking", "basin_soaked_anyway")
UNCERTAIN_SUPPLY = (*PEOPLES_WATER, "people_today", "other_use", "storage_limit", "stored_today", "city_groundwater_limit",
                    "city_wells_follow_demand")
UNCERTAIN_RIVER = (*PEOPLES_WATER, "people_today", "wastewater_share", "wastewater_to_river", "business_wastewater_share",
                   "storm_rain_summer", "storm_rain_winter")
UNCERTAIN_GROUND = (*UNCERTAIN_SUPPLY, "city_wells_deliver", "pima_mine_road_share", *LEVEL_ONLY)
UNCERTAIN_GREEN = (
    *PEOPLES_WATER, "people_today", "green_building_spread_out", "green_building_compact", "green_building_business",
    "green_rain_town_summer", "green_rain_town_winter", "green_rain_desert_summer", "green_rain_desert_winter",
    "basin_plants", "green_full_cover", "release_greening", "green_paved",
    "green_farm", "green_old_farm")
UNCERTAIN_BIRDS = ("birds_lost_to_paving", "birds_rain", "birds_greenness", *UNCERTAIN_GREEN)
UNCERTAIN = tuple(dict.fromkeys(UNCERTAIN_GROUND + UNCERTAIN_RIVER + UNCERTAIN_BIRDS + ("river_birds_release",)))

SUPPLY = "Each year's need is met from usual groundwater, river water, stored water and then more groundwater."
RIVER = "From treated wastewater, and from storm water that follows the rain of each season."
RIVER_BASINS = (" The basins would also keep some storm water out of the washes. How much is not known, so it widens the "
                "range and is not in the middle value.")
GROUNDWATER = ("From how the state's model of the Tucson basin answers changes in pumping by the city, farms and golf, in "
               "water stored at Pima Mine Road, in wastewater and water released downtown, and in recharge from rain and "
               "rain basins.")
WELLS_RUN_SHORT = (" In that model the city's wells deliver only about half of any extra pumping, so the rest is taken "
                   "from Avra Valley.")
GREEN = ("Over today's town, the desert that any choice builds on and the farms that retire. From rain, building, "
         "farms, golf, rain basins, watering and the strip along the river releases. Heat is not in it.")
BIRDS = "Desert species at a typical spot, from paving, greenness and rain. Mammals and reptiles are not in it."
FIRE = "From the rain of the winter and the summer before. Heat is not in it."
FIRE_LAND = (" New homes and business on the edge of town, and farms left open, lean fires up: people start most fires, and "
             "in 21 desert cities the partly built land had the most. No rule for how much passed its test, so it is not "
             "in a number.")
LARGE_FIRES = ("From heat alone. The range covers the rule and not the differences between climate models. Rain, plants "
               "and firefighting are not in it.")
UNTESTED_SMALL = " No test backs this number. It is given because the whole range is far under the limit for little change."
NOT_REACHED = {
    "cap_used": "Nothing chosen changes how much water the town needs or can take.",
    "stored": "Nothing chosen changes how much water is stored.",
    "shortage": "The town's supply covers its need in every year.",
    "groundwater": "Nothing chosen changes pumping, or the water that soaks into the ground.",
    "river_water": "Nothing chosen changes the rain or how much wastewater reaches the river. Releasing water downtown "
                   "only moves it along the river.",
    "greenness": "Nothing chosen changes rain, plants or buildings.",
    "desert_birds": "Nothing chosen changes rain, plants or paving.",
    "wildfire": "Nothing chosen changes rain, or the desert on the edge of town.",
    "large_fires": "These start in the mountains and open country. The rule follows heat, which only the climate changes.",
}


class Range(NamedTuple):
    low: float
    middle: float
    high: float


NOTHING = Range(0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Result:
    label: str
    evidence: str
    low: float | None  # None where there is no evidence for a number
    middle: float | None
    high: float | None
    inputs: str  # the assumed inputs that move it
    reason: str


class NearWells(NamedTuple):
    """One year of what moves the water level under the city: acre feet against today, and rain in percent."""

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

    cap_used: float  # acre feet, against today
    stored: float
    shortage: float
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

    def changed(self, **values) -> Case:
        """A copy with these values. dataclasses.replace does the same but took half the time of a run."""
        copy = object.__new__(Case)
        copy.__dict__.update(self.__dict__, **values)
        return copy


Moved = Mapping[str, tuple[Case, Case]]
Rule = Callable[[Case], float]


class Spread(NamedTuple):
    """A result's range, and how far each uncertain amount moves it."""

    range: Range
    moves: Mapping[str, float]


def summarize(middle: Case, moved: Moved, assumed: Collection[str]) -> dict[str, Result]:
    """The results of one year.

    Middle is the middle case. Moved holds it with one uncertain amount at a time at its low and its high value, which
    gives the ranges. Assumed names the amounts that no record measured.
    """
    def result(name: str, rule: Rule, uncertain: Sequence[str], rules: Sequence[str], reason: str, **more) -> Result:
        return make_result(name, rules, spread(rule, middle, moved, uncertain), reason, assumed, **more)

    rain = bool(middle.summer_rain or middle.winter_rain)
    return {
        "cap_used": result("cap_used", lambda c: c.cap_used, UNCERTAIN_SUPPLY, [], SUPPLY, adds_up=True),
        "stored": result("stored", lambda c: c.stored, UNCERTAIN_SUPPLY, [], SUPPLY, adds_up=True),
        "shortage": result("shortage", lambda c: c.shortage, UNCERTAIN_SUPPLY, [], SUPPLY, adds_up=True),
        "groundwater": result("groundwater", lambda c: c.level, UNCERTAIN_GROUND,
                              ["groundwater_urban"] + ["recharge_rain"] * rain,
                              GROUNDWATER + WELLS_RUN_SHORT * (middle.near_wells.pumped_less < 0)),
        "river_water": result("river_water", river_water, UNCERTAIN_RIVER, ["storm_water"] * rain,
                              RIVER + RIVER_BASINS * (middle.basin_acres > 0), adds_up=True,
                              left_out=-_kept_by_basins(middle)),
        "greenness": result("greenness", _greenness, UNCERTAIN_GREEN, _green_rules(middle), GREEN),
        "desert_birds": result("desert_birds", _desert_birds, UNCERTAIN_BIRDS,
                               ["birds_paving"] + ["birds_rain"] * rain + _green_rules(middle), BIRDS),
        "wildfire": _wildfire(middle),
        "large_fires": make_result("large_fires", ["large_fires"], Spread(middle.large_fires, {}), LARGE_FIRES, assumed),
    }


def make_result(name: str, rules: Sequence[str], found: Spread, reason: str, assumed: Collection[str],
                adds_up: bool = False, left_out: float = 0.0) -> Result:
    """The label, and the numbers where there is evidence for them. See DESIGN_NOTES.md, how a label is given.

    left_out is a part whose size is not known, at the most it could be. It widens the range.
    """
    r, limit = found.range, LITTLE_CHANGE[name]
    if not (any(r) or left_out):
        return Result("not connected", NO_NUMBER, None, None, None, "", NOT_REACHED.get(name, reason))
    inputs = {n: size for n, size in found.moves.items() if size and n in assumed}
    named = ", ".join(sorted(inputs))
    if not (rules or adds_up) and max(abs(r.low), abs(r.high)) < limit / 3:
        return Result("little change", "too small to matter", *r, named, reason + UNTESTED_SMALL)
    grades = [grade(rule) for rule in rules]
    unknown = abs(left_out) + (0.0 if adds_up else math.hypot(*inputs.values()))
    if "not supported" in grades or not (rules or adds_up) or (unknown > limit and unknown >= abs(r.middle)):
        return lean(r.middle + left_out, reason, named)
    r = Range(r.low + min(0.0, left_out), r.middle, r.high + max(0.0, left_out))
    evidence = ADDS_UP if adds_up else max(
        [g for g in grades if g != "too small to matter"] or ["too small to matter"], key=OUTCOMES.index)
    return Result(_label(r, limit), evidence, *r, named, reason)


def lean(way: float, reason: str, inputs: str = "") -> Result:
    """A direction with its physical reason, and no number."""
    if not way:
        raise ValueError("a lean needs a direction")
    return Result("leans up" if way > 0 else "leans down", NO_NUMBER, None, None, None, inputs, reason)


def _label(r: Range, limit: float) -> str:
    """A middle under the limit is little change, unless the range passes the limit on one side only."""
    if abs(r.middle) < limit:
        up, down = r.high >= limit, r.low <= -limit
        return "little change" if up == down else "leans up" if up else "leans down"
    way = "up" if r.middle > 0 else "down"
    return way if r.low > 0 or r.high < 0 else f"leans {way}"


def spread(rule: Rule, middle: Case, moved: Moved, names: Sequence[str],
           base: Case | None = None, base_moved: Moved | None = None) -> Spread:
    """The middle value, and a range from moving each uncertain amount on its own.

    The moves are combined as the square root of the sum of squares, which treats the amounts as independent. With a
    base, everything is the difference from it, with each amount moved in both at once.
    """
    value = rule(middle) - (rule(base) if base else 0)
    down = up = 0.0
    moves = {}
    for name in names:
        if name in moved:
            ends = [rule(case) for case in moved[name]]
            if base and base_moved:
                ends = [end - rule(case) for end, case in zip(ends, base_moved[name], strict=True)]
            changes = [end - value for end in ends]
            moves[name] = max(map(abs, changes))
            down += min(0.0, *changes) ** 2
            up += max(0.0, *changes) ** 2
    return Spread(Range(value - math.sqrt(down), value, value + math.sqrt(up)), moves)


def _wildfire(c: Case) -> Result:
    """Rain has a tested rule. Building on the edge of town and farms left open have only a direction, up."""
    edge = sum(acres for acres, _ in c.built_on_desert) + c.farm_acres[0] - c.farm_acres[1]
    rain = make_result("wildfire", ["fires_rain"], Spread(_fires(c.winter_rain, c.summer_rain_before), {}), FIRE, ())
    if not edge:
        return rain
    if rain.label in ("not connected", "little change"):
        return lean(1, FIRE + FIRE_LAND)
    label = "leans down" if rain.label == "down" else rain.label
    return replace(rain, label=label, reason=FIRE + FIRE_LAND)


def river_water(c: Case) -> float:
    """Acre feet a year in the river and its washes."""
    return wastewater(c) + _storm_water(c)


def wastewater(c: Case) -> float:
    """Acre feet a year. Releases downtown are not here: they move water along the river and add none."""
    a = c.amounts
    treated = c.home_water_added * a["wastewater_share"] + c.business_water_added * a["business_wastewater_share"]
    return treated * a["wastewater_to_river"] - c.recycled_water_taken


def _kept_by_basins(c: Case) -> float:
    """The most storm water that rain basins could keep out of the washes, acre feet a year."""
    return c.basin_acres * c.amounts["basin_soaking"]


def _storm_water(c: Case) -> float:
    """Acre feet a year. Flow changes by a power of the season's rain."""
    a = c.amounts
    return sum(a[f"storm_water_{season}"] * ((1 + rain / 100) ** a[f"storm_rain_{season}"] - 1)
               for season, rain in (("summer", c.summer_rain), ("winter", c.winter_rain)))


def _new_land_outside_town(a: Mapping[str, float]) -> float:
    """Acres of desert outside town that some combination builds on. The rest of the new land is inside it."""
    most = a["people_large_growth"] / 1000 * a["acres_spread_out"] + max(a["business_acres"], a["data_center_acres"])
    return most - a["new_land_in_town"]


def _green_rules(c: Case) -> list[str]:
    rules = []
    if c.summer_rain or c.winter_rain:
        rules += ["greenness_rain_town", "greenness_rain_desert"]
    if any(acres for acres, _ in c.built_on_desert) or c.farm_acres[1] or c.golf_acres[1]:
        rules.append("greenness_building")
    if c.farm_acres[0]:
        rules.append("closed_farms")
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


def _paving_on_birds(c: Case) -> float:
    """Share of species gained over the fixed area."""
    a = c.amounts
    lost = a["birds_lost_to_paving"]
    area = a["town_acres"] + _new_land_outside_town(a) + a["farm_acres_retired"]
    change = sum(acres * ((1 - lost) ** (paving / 10) - 1) for acres, paving in c.paved)
    return (change + c.green_space_acres * (1 - (1 - lost) ** 10)) / area


def rain_on_birds(c: Case) -> float:
    """Share of species gained. The seasons bring about the same rain."""
    return (c.summer_rain + c.winter_rain) / 2 * c.amounts["birds_rain"] / 100


def _desert_birds(c: Case) -> float:
    a = c.amounts
    greener = _greenness(c) / 100 * a["green_town"] / 0.1 * a["birds_greenness"]
    return 100 * ((1 + _paving_on_birds(c)) * (1 + rain_on_birds(c)) * (1 + greener) - 1)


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
        return NOTHING
    winter_mm, summer_mm, (level, by_winter, by_summer) = load_fire_rule()

    def fires(w: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.exp(level + by_winter * (w[:, None] - 150) / 50 + by_summer * (s[:, None] - 150) / 50).mean(0)

    change = 100 * (fires(winter_mm * (1 + winter / 100), summer_mm * (1 + summer_before / 100))
                    / fires(winter_mm, summer_mm) - 1)
    low, high = np.percentile(change[1:], [2.5, 97.5])
    return Range(float(low), float(change[0]), float(high))
