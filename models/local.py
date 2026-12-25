"""The same rules as results.py, over only the land or river that a choice changes.

The results over the town spread each change over the whole of it. These show it where it happens. A place is listed
only when the combination has it: with no new homes there is no land under new homes to measure.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import partial

from models.results import (
    ADDS_UP,
    UNCERTAIN_BIRDS,
    UNCERTAIN_GREEN,
    Case,
    Moved,
    Result,
    Rule,
    lean,
    make_result,
    rain_on_birds,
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
    "desert_birds": "Desert bird species at a typical spot in that place, percent change from today",
    "river_birds": "River bird species on a bird list there, percent change from today",
    "river_water": "Water released into the river there, change in acre feet a year",
}
SAME_LAND = "Only the land in this place, against the same land today."
GREEN_SPACE = ("Desert plants are greener than pavement. How much is not tested: no pavement was followed as it was "
               "taken up.")
GREEN_SPACE_BIRDS = ("Less pavement means more desert species, by the rule for paving. Land that goes from all paved to "
                     "none is far outside what that rule was tested on.")
FARMS = (SAME_LAND + " Closed farms ended as green as the desert beside them. Closed golf courses are taken to do the "
         "same, which was not tested.")
FARM_BIRDS_OPEN = "Desert plants come back where crops and turf were. No closed farm's birds were followed."
FARM_BIRDS_BUILT = "Industry paves most of this land. No farm's birds were followed as it was built on."
BASINS = "Only the ground inside the basins, against the town's average today."
RELEASED = ("The city's full permit less what it releases today. The city sends this water to the river farther north "
            "already, so the river as a whole gains none. Storm water is not in it.")
STRIP = ("Plants along the river get more water. One of the two release sites with records got greener than other "
         "stretches, and the one downtown did not.")
RIVER_BIRDS = ("Against places on dry channels, from before to after the releases of 2019. Desert species rose there as "
               "well, so part of the gain may not come from the water.")


@dataclass(frozen=True)
class LocalResult:
    place: str
    name: str
    acres: float
    result: Result


def summarize_local(middle: Case, moved: Moved, assumed: Collection[str]) -> list[LocalResult]:
    """The local results of one year, from the middle case and its moved versions."""
    found = []
    rain = bool(middle.summer_rain or middle.winter_rain)
    town_rain, desert_rain = ["greenness_rain_town"] * rain, ["greenness_rain_desert"] * rain

    def add(place: str, name: str, acres: float, rule: Rule, uncertain: Sequence[str], rules: Sequence[str],
            reason: str) -> None:
        found.append(LocalResult(place, name, acres,
                                 make_result(name, rules, spread(rule, middle, moved, uncertain), reason, assumed)))

    def add_lean(place: str, name: str, acres: float, way: float, reason: str) -> None:
        found.append(LocalResult(place, name, acres, lean(way, reason)))

    for i, place in enumerate(("new homes", "new business land")):
        acres = middle.built_on_desert[i][0]
        if acres:
            green = ["greenness_building", *town_rain]
            add(place, "greenness", acres, partial(_built_green, i), UNCERTAIN_GREEN, green, SAME_LAND)
            add(place, "desert_birds", acres, partial(_built_birds, i), UNCERTAIN_BIRDS,
                ["birds_paving", *green] + ["birds_rain"] * rain, SAME_LAND + " The rule compares places.")
    if middle.green_space_acres:
        add_lean("green space", "greenness", middle.green_space_acres, 1, GREEN_SPACE)
        add_lean("green space", "desert_birds", middle.green_space_acres, 1, GREEN_SPACE_BIRDS)
    retired = middle.farm_acres[0] + middle.golf_acres[0]
    if retired:
        place, built = "retired farms and golf", middle.farm_acres[1] + middle.golf_acres[1]
        add(place, "greenness", retired, _retired, UNCERTAIN_GREEN,
            ["closed_farms"] + (["greenness_building", *town_rain] if built else desert_rain), FARMS)
        add_lean(place, "desert_birds", retired, -1 if built else 1, FARM_BIRDS_BUILT if built else FARM_BIRDS_OPEN)
    if middle.basin_acres:
        add("rain basins", "greenness", middle.basin_acres, _basins, UNCERTAIN_GREEN, ["basins", *town_rain], BASINS)
    if middle.release_added:
        place, strip, added = "downtown river", middle.amounts["release_strip_acres"], middle.release_added
        found.append(LocalResult(place, "river_water", strip, Result("up", ADDS_UP, added, added, added, "", RELEASED)))
        add_lean(place, "greenness", strip, 1, STRIP)
        add(place, "river_birds", strip, lambda c: 100 * c.amounts["river_birds_release"], ("river_birds_release",),
            ["river_birds_release"], RIVER_BIRDS)
    return found


def _built(c: Case, i: int) -> float:
    """Share of greenness gained. Built land follows rain as the town does."""
    return (1 + c.built_on_desert[i][1]) * (1 + rain_on_greenness(c)[0]) - 1


def _built_green(i: int, c: Case) -> float:
    return 100 * _built(c, i)


def _built_birds(i: int, c: Case) -> float:
    a = c.amounts
    paving = c.paved[i][1] if i == 0 else a["paving_business"]
    greener = _built(c, i) * a["green_desert"]
    return 100 * ((1 - a["birds_lost_to_paving"]) ** (paving / 10) * (1 + rain_on_birds(c))
                  * (1 + greener / 0.1 * a["birds_greenness"]) - 1)


def _retired(c: Case) -> float:
    a = c.amounts
    town_rain, desert_rain = rain_on_greenness(c)
    acres, built = c.farm_acres[0] + c.golf_acres[0], c.farm_acres[1] + c.golf_acres[1]
    before = (c.farm_acres[0] * a["green_farm"] + c.golf_acres[0] * a["green_golf"]) / acres
    industry = a["green_desert"] * (1 + a["green_building_business"]) * (1 + town_rain)
    after = built / acres * industry + (1 - built / acres) * a["green_old_farm"] * (1 + desert_rain)
    return 100 * (after / before - 1)


def _basins(c: Case) -> float:
    a = c.amounts
    return 100 * (rain_on_greenness(c)[0] + a["basin_plants"] * a["green_full_cover"] / a["green_town"])
