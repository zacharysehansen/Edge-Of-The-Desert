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
    GREEN_SPACE,
    UNCERTAIN_BIRDS,
    UNCERTAIN_DESERT_BIRDS,
    UNCERTAIN_GREEN,
    Case,
    Moved,
    Result,
    make_result,
    natives_from_greenness,
    rain_on_greenness,
    spread,
)

PLACES = {
    "new homes": "The desert that new homes, and the streets and shops that come with them, are built on",
    "new business land": "The desert that new businesses or data centers are built on",
    "green space": "Pavement in town that is taken up and planted with desert plants",
    "retired farms and golf": "The farms and golf courses that close",
    "rain basins": "The ground inside new rain basins",
    "downtown river": "The Santa Cruz River downtown, below the city's release point, and the strip within 45 meters",
}
LOCAL_RESULTS = {
    "greenness": "Summer greenness from satellites (NDVI) of that place, percent change from today",
    "wildlife": "Native bird species of all kinds at a typical spot in that place, percent change from today. For the "
                "downtown river, native river species",
    "desert_birds": "Desert bird species at a typical spot in that place, percent change from today",
    "river_water": "Water released into the river there, change in acre feet a year",
}
GREEN = "Only the land in this place, against the same land today."
BIRDS = "Only the land in this place, against the same land today. The rule compares places."
RIVER_BIRDS = ("River species on a bird list there, against places on dry channels, from before to after the releases of "
               "2019. Desert species rose there as well, so part of the gain may not come from the water.")
BASINS = "Only the ground inside the basins, against the town's average today."
RELEASED = ESTIMATE.format("the city's full permit less what it releases today. The city sends this water to the river "
                           "farther north already, so the river as a whole gains none. Storm water is not in it.")
STRIP = ESTIMATE.format("the effect of releases on greenness failed its test.")

Kept = Callable[[Case, float, float], float]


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
        names: tuple[str, ...] = {"greenness": UNCERTAIN_GREEN, "wildlife": UNCERTAIN_BIRDS,
                                  "desert_birds": UNCERTAIN_DESERT_BIRDS}.get(name, ())
        if rules == ["river_birds_release"]:
            names = ("river_birds_release",)
        found.append(LocalResult(place, name, acres,
                                 make_result(rules, spread(rule, middle, moved, names), reason, untested)))

    for i, place in enumerate(("new homes", "new business land")):
        acres = middle.built_on_desert[i][0]
        if acres:
            add(place, "greenness", acres, partial(_built_green, i), ["greenness_building", *town_rain], GREEN)
            green = ["greenness_building", *town_rain]
            add(place, "wildlife", acres, partial(_built_birds, i, natives), ["natives_paving", *green], BIRDS)
            add(place, "desert_birds", acres, partial(_built_birds, i, desert_birds), ["birds_paving", *green], BIRDS,
                BIRDS_RAIN if rain else "")
    if middle.green_space_acres:
        place, acres = "green space", middle.green_space_acres
        add(place, "greenness", acres, lambda c: 100 * _planted(c) / c.amounts["green_paved"], [], GREEN, GREEN_SPACE)
        add(place, "wildlife", acres, partial(_planted_birds, natives), ["natives_paving"], BIRDS, GREEN_SPACE)
        add(place, "desert_birds", acres, partial(_planted_birds, desert_birds), ["birds_paving"], BIRDS, GREEN_SPACE)
    retired = middle.farm_acres[0] + middle.golf_acres[0]
    if retired:
        place = "retired farms and golf"
        add(place, "greenness", retired, lambda c: 100 * _retired(c)[0], [], GREEN, FARMS)
        add(place, "wildlife", retired, partial(_retired_birds, natives), ["natives_paving"], BIRDS, FARMS)
        add(place, "desert_birds", retired, partial(_retired_birds, desert_birds), ["birds_paving"], BIRDS, FARMS)
    if middle.basin_acres:
        add("rain basins", "greenness", middle.basin_acres, _basins, ["basins", *town_rain], BASINS)
    if middle.release_added:
        strip = middle.amounts["release_strip_acres"]
        add("downtown river", "river_water", strip, lambda c: c.release_added, [], "Water released downtown.", RELEASED)
        add("downtown river", "greenness", strip, _strip, [], GREEN, STRIP)
        add("downtown river", "wildlife", strip, lambda c: 100 * c.amounts["river_birds_release"], ["river_birds_release"],
            RIVER_BIRDS)
    return found


def _built(c: Case, i: int) -> float:
    """Share of greenness gained. Built land follows rain as the town does."""
    return (1 + c.built_on_desert[i][1]) * (1 + rain_on_greenness(c)[0]) - 1


def _built_green(i: int, c: Case) -> float:
    return 100 * _built(c, i)


def natives(c: Case, paving: float, greener: float) -> float:
    """Share of native species kept with this much more paving, in points, and this much more greenness."""
    a = c.amounts
    return (1 - a["natives_lost_to_paving"]) ** (paving / 10) * natives_from_greenness(a, greener)


def desert_birds(c: Case, paving: float, greener: float) -> float:
    a = c.amounts
    rain = (c.summer_rain + c.winter_rain) / 2 * a["birds_rain"] / 100
    return (1 - a["birds_lost_to_paving"]) ** (paving / 10) * (1 + rain) * (1 + greener / 0.1 * a["birds_greenness"])


def _built_birds(i: int, kept: Kept, c: Case) -> float:
    paving = c.paved[i][1] if i == 0 else c.amounts["paving_business"]
    return 100 * (kept(c, paving, _built(c, i) * c.amounts["green_desert"]) - 1)


def _planted(c: Case) -> float:
    """Greenness score gained where desert plants replace pavement."""
    return c.amounts["green_desert"] * (1 + rain_on_greenness(c)[1]) - c.amounts["green_paved"]


def _planted_birds(kept: Kept, c: Case) -> float:
    return 100 * (kept(c, -100, _planted(c)) - 1)


def _retired_before(c: Case) -> float:
    a = c.amounts
    return (c.farm_acres[0] * a["green_farm"] + c.golf_acres[0] * a["green_golf"]) / (c.farm_acres[0] + c.golf_acres[0])


def _retired(c: Case) -> tuple[float, float, float]:
    """Share of greenness gained, the same in greenness score, and the share of the land built on."""
    a = c.amounts
    town_rain, desert_rain = rain_on_greenness(c)
    acres, built = c.farm_acres[0] + c.golf_acres[0], c.farm_acres[1] + c.golf_acres[1]
    before = _retired_before(c)
    industry = a["green_desert"] * (1 + a["green_building_business"]) * (1 + town_rain)
    after = built / acres * industry + (1 - built / acres) * a["green_old_farm"] * (1 + desert_rain)
    return after / before - 1, after - before, built / acres


def _retired_birds(kept: Kept, c: Case) -> float:
    """Built and open parts together, each against the farm or golf course it was."""
    a = c.amounts
    town_rain, desert_rain = rain_on_greenness(c)
    _, _, built = _retired(c)
    before = _retired_before(c)
    industry = a["green_desert"] * (1 + a["green_building_business"]) * (1 + town_rain)
    scrub = a["green_old_farm"] * (1 + desert_rain)
    return 100 * (built * kept(c, a["paving_business"], industry - before) + (1 - built) * kept(c, 0, scrub - before) - 1)


def _basins(c: Case) -> float:
    a = c.amounts
    return 100 * (rain_on_greenness(c)[0] + a["basin_plants"] * a["green_full_cover"] / a["green_town"])


def _strip(c: Case) -> float:
    a = c.amounts
    return 100 * (rain_on_greenness(c)[0] + a["release_greening"] / a["green_release_strip"])
