"""The same rules as results.py, over only the land or river that a choice changes.

The citywide results spread each change over the whole town. These show it where it happens. A place is listed only
when the combination has it: with no new homes there is no land under new homes to measure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from models.results import (
    BIRDS_RAIN,
    ESTIMATE,
    FARMS,
    UNCERTAIN_BIRDS,
    UNCERTAIN_GREEN,
    Case,
    Moved,
    Result,
    make_result,
    rain_on_greenness,
    spread,
)

PLACES = {
    "new homes": "The desert that new homes, and the streets and shops that come with them, are built on",
    "new business land": "The desert that new businesses or data centers are built on",
    "retired farms and golf": "The farms and golf courses that close",
    "rain basins": "The ground inside new rain basins",
    "downtown river": "The Santa Cruz River downtown, below the city's release point, and the strip within 45 meters",
}
LOCAL_RESULTS = {
    "greenness": "Summer greenness from satellites (NDVI) of that place, percent change from today",
    "wildlife": "Desert bird species at a typical spot in that place, percent change from today",
    "river_water": "Water released into the river there, change in acre feet a year",
}
GREEN = "Only the land in this place, against the same land today."
BIRDS = ("Only the land in this place, against the same land today, from paving, greenness and rain. The rule passed "
         "between places but failed over time.")
BASINS = "Only the ground inside the basins, against the town's average today."
RELEASED = ESTIMATE.format("the city's full permit less what it releases today. The city sends this water to the river "
                           "farther north already, so the river as a whole gains none. Storm water is not in it.")
STRIP = ESTIMATE.format("the effect of releases on greenness failed its test.")


@dataclass(frozen=True)
class LocalResult:
    place: str
    name: str
    acres: float
    result: Result


def summarize_local(middle: Case, moved: Moved) -> list[LocalResult]:
    """The local results of one year, from the middle case and its moved versions."""
    found = []
    rain = bool(middle.summer_rain or middle.winter_rain)
    town_rain = ["greenness_rain_town"] * rain

    def add(place: str, name: str, acres: float, rule: Callable[[Case], float], rules: Sequence[str], reason: str,
            untested: str = "") -> None:
        names = {"greenness": UNCERTAIN_GREEN, "wildlife": UNCERTAIN_BIRDS}.get(name, ())
        found.append(LocalResult(place, name, acres,
                                 make_result(rules, spread(rule, middle, moved, names), reason, untested)))

    for i, place in enumerate(("new homes", "new business land")):
        acres = middle.built_on_desert[i][0]
        if acres:
            add(place, "greenness", acres, partial(_built_green, i), ["greenness_building", *town_rain], GREEN)
            add(place, "wildlife", acres, partial(_built_birds, i), ["birds_paving"], BIRDS, BIRDS_RAIN if rain else "")
    retired = middle.farm_acres[0] + middle.golf_acres[0]
    if retired:
        place = "retired farms and golf"
        add(place, "greenness", retired, lambda c: 100 * _retired(c)[0], [], GREEN, FARMS)
        add(place, "wildlife", retired, _retired_birds, ["birds_paving"], BIRDS, FARMS)
    if middle.basin_acres:
        add("rain basins", "greenness", middle.basin_acres, _basins, ["basins", *town_rain], BASINS)
    if middle.release_added:
        strip = middle.amounts["release_strip_acres"]
        add("downtown river", "river_water", strip, lambda c: c.release_added, [], "Water released downtown.", RELEASED)
        add("downtown river", "greenness", strip, _strip, [], GREEN, STRIP)
    return found


def _built(c: Case, i: int) -> float:
    """Share of greenness gained. Built land follows rain as the town does."""
    return (1 + c.built_on_desert[i][1]) * (1 + rain_on_greenness(c)[0]) - 1


def _built_green(i: int, c: Case) -> float:
    return 100 * _built(c, i)


def _built_birds(i: int, c: Case) -> float:
    paving = c.paved[i][1] if i == 0 else c.amounts["paving_business"]
    return _birds(c, _kept(c, paving), _built(c, i) * c.amounts["green_desert"])


def _kept(c: Case, paving: float) -> float:
    return (1 - c.amounts["birds_lost_to_paving"]) ** (paving / 10)


def _birds(c: Case, kept: float, greener: float) -> float:
    a = c.amounts
    rain = (c.summer_rain + c.winter_rain) / 2 * a["birds_rain"] / 100
    return 100 * (kept * (1 + rain) * (1 + greener / 0.1 * a["birds_greenness"]) - 1)


def _retired(c: Case) -> tuple[float, float, float]:
    """Share of greenness gained, the same in greenness score, and the share of the land built on."""
    a = c.amounts
    town_rain, desert_rain = rain_on_greenness(c)
    acres, built = c.farm_acres[0] + c.golf_acres[0], c.farm_acres[1] + c.golf_acres[1]
    before = (c.farm_acres[0] * a["green_farm"] + c.golf_acres[0] * a["green_golf"]) / acres
    industry = a["green_desert"] * (1 + a["green_building_business"]) * (1 + town_rain)
    after = built / acres * industry + (1 - built / acres) * a["green_old_farm"] * (1 + desert_rain)
    return after / before - 1, after - before, built / acres


def _retired_birds(c: Case) -> float:
    _, greener, built = _retired(c)
    return _birds(c, 1 + built * (_kept(c, c.amounts["paving_business"]) - 1), greener)


def _basins(c: Case) -> float:
    a = c.amounts
    return 100 * (rain_on_greenness(c)[0] + a["basin_plants"] * a["green_full_cover"] / a["green_town"])


def _strip(c: Case) -> float:
    a = c.amounts
    return 100 * (rain_on_greenness(c)[0] + a["release_greening"] / a["green_release_strip"])
