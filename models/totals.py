"""One combination in, its yearly water and land out.

Each combination is run three times: an easy case, the middle and a hard case, where
every amount that has a range sits at the end that puts less or more strain on the
supply. Each case adds up on its own. Low and high of the water are the ends of the three.
The results have their own ranges: see summarize in results.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace

from models.choices import Amount, Combination, Plan, load_amounts, plan
from models.local import LocalResult, summarize_local
from models.results import CHANGES_YEARS, LEVEL_ONLY, UNCERTAIN, Case, NearWells, Range, Result, summarize

FIRST_YEAR, LAST_YEAR = 2026, 2100
YEARS = range(FIRST_YEAR, LAST_YEAR + 1)
TODAY = Combination("P-5", "none", "none", "today")
CASES = ("easy", "middle", "hard")
ACRE_FEET_PER_GALLON_A_DAY = 365 / 325_851

WATER = {
    "needed": "Drinking water the town needs, acre feet",
    "river": "Colorado River water the city could take, acre feet",
    "river_used": "Colorado River water used that year, acre feet",
    "river_to_storage": "Colorado River water stored underground that year, acre feet",
    "river_left": "Colorado River water not taken because storage was full, acre feet",
    "from_storage": "Stored water used that year, acre feet",
    "groundwater": "Groundwater the city pumped in all, acre feet",
    "groundwater_city": "The part pumped from wells under the city, acre feet",
    "groundwater_avra": "The part pumped from Avra Valley, west of the city, acre feet",
    "shortage": "Water needed that nothing supplied, acre feet",
    "stored": "Water in storage at the end of the year, acre feet",
    "recycled": "Recycled water put to new use by data centers or downtown releases, acre feet",
    "farm_golf_retired": "Water that retired farms and golf courses no longer use, acre feet",
    "farm_golf_groundwater_retired": "The part of that water that was pumped, acre feet",
}


class WaterBalanceError(RuntimeError):
    """A year's water did not add up."""


@dataclass(frozen=True)
class Year:
    year: int
    people: float
    homes_acres: float
    business_acres: float
    farm_acres_retired: float
    farm_acres_built: float
    basin_acres: float
    rain_summer: float  # percent change from today
    rain_winter: float
    water: Mapping[str, Range]
    results: dict[str, Result]
    local: list[LocalResult]  # only the places this combination changes


def run(combination: Combination, amounts: Mapping[str, Amount] | None = None) -> list[Year]:
    """Yearly water and land for one combination, 2026 to 2100."""
    amounts = load_amounts() if amounts is None else amounts
    cases = [_run_case(combination, _at(amounts, case)) for case in CASES]
    moved = _moved(combination, amounts, [y["case"] for y in cases[1]])
    years = []
    for i, (year, *three) in enumerate(zip(YEARS, *cases, strict=True)):
        water = {}
        for name in WATER:
            values = [case[name] for case in three]
            water[name] = Range(min(values), values[1], max(values))
        land = {f.name: three[1][f.name] for f in fields(Year) if f.name not in ("year", "water", "results", "local")}
        moves = {n: (low[i], high[i]) for n, (low, high) in moved.items()}
        years.append(Year(year=year, water=water, results=summarize([case["case"] for case in three], moves),
                          local=summarize_local(three[1]["case"], moves), **land))
    return years


def _moved(combination: Combination, amounts: Mapping[str, Amount],
           middle: list[Case]) -> dict[str, tuple[list[Case], list[Case]]]:
    """The middle case again with one uncertain amount at a time at its low and its high value."""
    usual = _at(amounts, "middle")
    usual_plan = plan(combination, usual)
    moved = {}
    for name in UNCERTAIN:
        amount = amounts[name]
        if amount.low == amount.high:
            continue
        ends = []
        for value in (amount.low, amount.high):
            changed = {**usual, name: value}
            if name in LEVEL_ONLY:
                ends.append(_with_levels(middle, changed))
            elif name not in CHANGES_YEARS and plan(combination, changed) == usual_plan:  # the totals stay as they are
                ends.append([replace(case, amounts=changed) for case in middle])
            else:
                ends.append([year["case"] for year in _run_case(combination, changed)])
        moved[name] = (ends[0], ends[1])
    return moved


def next_level(level: float, w: NearWells, a: Mapping[str, float]) -> float:
    """Feet against today near the city wells, one year on. Water far away counts by the share that reaches them."""
    recharge = a["recharge_near_wells"] * ((1 + w.summer_rain / 100) ** a["recharge_rain_summer"]
                                           * (1 + w.winter_rain / 100) ** a["recharge_rain_winter"] - 1)
    added = (w.pumped_less + recharge + w.golf * a["golf_reach"] + w.released * a["downtown_release_reach"]
             + w.pima_mine_road * a["pima_mine_road_reach"])
    return level * (1 - a["level_recovery"]) + added / 10_000 * a["feet_per_10000_acre_feet"]


def _with_levels(cases: list[Case], a: dict[str, float]) -> list[Case]:
    """The same years with only the well levels worked out again."""
    level, changed = 0.0, []
    for case in cases:
        level = next_level(level, case.near_wells, a)
        changed.append(replace(case, level=level, amounts=a))
    return changed


def _at(amounts: Mapping[str, Amount], case: str) -> dict[str, float]:
    """Every amount at the end of its range that belongs to this case."""
    if case == "middle":
        return {a.name: a.value for a in amounts.values()}
    return {a.name: a.high if a.high_eases == (case == "easy") else a.low
            for a in amounts.values()}


def _run_case(combination: Combination, a: dict[str, float]) -> list[dict]:
    p = plan(combination, a)
    stored = a["stored_today"]
    years: list[dict] = []
    summer = level = 0.0
    needed_today = a["people_today"] * (a["home_use"] + a["other_use"]) * ACRE_FEET_PER_GALLON_A_DAY
    for year in YEARS:
        by_2100 = (year - FIRST_YEAR + 1) / len(YEARS)
        arrived = min(1.0, (year - FIRST_YEAR + 1) / a["years_to_arrive"])
        new_people = p.people_added * by_2100
        kept = 1 - a["use_cut_by_2100"] * by_2100
        home_use = kept * (a["people_today"] * a["home_use"] + new_people * p.new_home_use) * (
            1 - p.price_cut * arrived)
        people = a["people_today"] + new_people
        needed = ((home_use + people * a["other_use"] * kept) * ACRE_FEET_PER_GALLON_A_DAY
                  + p.business_drinking_water * arrived)
        before_sale, river = _river(year, p, a)
        usual = min(p.groundwater_limit, a["city_groundwater_today"] * (
            1 + a["city_wells_follow_demand"] * (needed / needed_today - 1)))
        supply = share_out(needed, river, stored, usual,
                           p.groundwater_limit, a["storage_limit"], p.river_share_first)
        stored = supply["stored"]
        recycled = p.data_center_recycled * arrived + p.downtown_release_added
        if recycled > a["recycled_water_unsold"]:
            raise WaterBalanceError(f"{year}: {recycled} acre feet of recycled water is not there")
        farm_acres = p.farm_acres_retired * arrived
        farm_water = farm_acres * a["farm_use"]
        golf = p.golf_groundwater_retired * arrived
        # Farms lose the same share of river water as the city and pump no more for it.
        river_lost = farm_water * a["farm_share_colorado_river"] * (1 - before_sale / a["river_right"])
        summer_before = summer
        summer, winter = _rain(year, p, a)
        homes_acres = p.homes_acres * by_2100
        business_acres = p.business_acres * arrived
        farm_acres_built = p.farm_acres_built * arrived
        golf_acres_built = p.golf_acres_built * arrived
        basin_acres = p.basin_acres * by_2100 + p.business_basin_acres * arrived
        city_pumping = min(supply["groundwater"], max(usual, p.city_wells_limit))
        near_wells = NearWells(a["city_groundwater_today"] - city_pumping, golf, p.downtown_release_added,
                               (before_sale - a["river_right"]) * a["pima_mine_road_share"], summer, winter)
        level = next_level(level, near_wells, a)
        case = Case(
            level=level,
            near_wells=near_wells,
            todays_conditions=combination == TODAY and a["use_cut_by_2100"] == 0,
            home_water_added=(home_use - a["people_today"] * a["home_use"]) * ACRE_FEET_PER_GALLON_A_DAY,
            business_water_added=p.business_drinking_water * arrived,
            recycled_water_taken=p.data_center_recycled * arrived,
            winter_rain=winter,
            summer_rain_before=summer_before,
            homes_added=homes_acres > 0,
            paved=((homes_acres, p.new_home_paving),
                   (business_acres + farm_acres_built + golf_acres_built, a["paving_business"])),
            built_on_desert=((homes_acres, p.new_home_greenness),
                             (business_acres, p.business_greenness)),
            farm_acres=(farm_acres, farm_acres_built),
            golf_acres=(p.golf_acres_retired * arrived, golf_acres_built),
            basin_acres=basin_acres,
            release_added=p.downtown_release_added,
            price_cut=p.price_cut * arrived,
            water_saved_by_price=home_use * p.price_cut * arrived / (1 - p.price_cut * arrived) * ACRE_FEET_PER_GALLON_A_DAY,
            summer_rain=summer,
            amounts=a,
        )
        years.append({
            "case": case,
            "people": people,
            "homes_acres": homes_acres,
            "business_acres": business_acres,
            "farm_acres_retired": farm_acres,
            "farm_acres_built": farm_acres_built,
            "basin_acres": basin_acres,
            "rain_summer": summer,
            "rain_winter": winter,
            "needed": needed,
            **supply,
            "groundwater_city": city_pumping,
            "groundwater_avra": supply["groundwater"] - city_pumping,
            "recycled": recycled,
            "farm_golf_retired": farm_water - river_lost + golf,
            "farm_golf_groundwater_retired": farm_water * a["farm_share_groundwater"] + golf,
        })
    return years


def _river(year: int, p: Plan, a: dict[str, float]) -> tuple[float, float]:
    """The city's river water, before and after the one sale already made."""
    if not p.river_cuts_begin_2027 or year < 2027:
        return a["river_right"], a["river_right"]
    if year == 2027:
        return a["river_early_cut"], a["river_early_cut"] - a["river_sold_2027"]
    if year == 2028:
        return a["river_early_cut"], a["river_early_cut"]
    return p.river_from_2029, p.river_from_2029


def _rain(year: int, p: Plan, a: dict[str, float]) -> tuple[float, float]:
    """Percent change in summer and winter rain: the climate models' path to the climate's own amount, then steady."""
    summer = _on_path(year, p.summer_path, p.summer_rain, a["rain_change_done"])
    winter = _on_path(year, p.winter_path, p.winter_rain, a["rain_change_done"])
    if p.drought and a["drought_first_year"] <= year <= a["drought_last_year"]:
        summer, winter = min(summer, a["summer_rain_drought"]), min(winter, a["winter_rain_drought"])
    return summer, winter


def _on_path(year: int, path: tuple[float, ...], end: float, done: float) -> float:
    """The models' path, shifted evenly so that it starts at no change today and ends at the climate's amount."""
    if not path:
        return 0.0
    share = min(1.0, (year - FIRST_YEAR) / (done - FIRST_YEAR))
    if share == 1:
        return end
    place = share * (len(path) - 2)  # the last entry but one is 2085
    i = int(place)
    value = path[i] + (path[i + 1] - path[i]) * (place - i)
    return value - path[0] * (1 - share) + (end - path[-2]) * share


def share_out(needed: float, river: float, stored: float, usual_groundwater: float,
              groundwater_limit: float, storage_limit: float,
              river_share_first: float = 1.0) -> dict[str, float]:
    """Meet one year's need in the agreed order and store the river water left over.

    Usual groundwater, river water, stored water, then groundwater to the limit. When only
    a share of the river water is used first, groundwater to the limit comes straight after
    it, then the rest of the river water, then stored water. River water that storage has no
    room for is used in place of any groundwater past the usual amount.
    """
    used = {"river": 0.0, "stored": 0.0, "groundwater": 0.0}
    limits = {"river": river, "stored": stored, "groundwater": groundwater_limit}
    order = [("groundwater", usual_groundwater), ("river", river * river_share_first)]
    if river_share_first < 1:
        order += [("groundwater", groundwater_limit), ("river", river), ("stored", stored)]
    else:
        order += [("stored", stored), ("groundwater", groundwater_limit)]
    missing = needed
    for source, up_to in order:
        take = max(0.0, min(missing, min(up_to, limits[source]) - used[source]))
        used[source] += take
        missing -= take
    room = storage_limit - (stored - used["stored"])
    to_storage = min(river - used["river"], room)
    spare = river - used["river"] - to_storage
    swap = min(spare, max(0.0, used["groundwater"] - usual_groundwater))
    used["river"] += swap
    used["groundwater"] -= swap
    out = {
        "river": river,
        "river_used": used["river"],
        "river_to_storage": to_storage,
        "river_left": river - used["river"] - to_storage,
        "from_storage": used["stored"],
        "groundwater": used["groundwater"],
        "shortage": missing,
        "stored": stored - used["stored"] + to_storage,
    }
    _check(needed, stored, storage_limit, out)
    return out


def _check(needed: float, stored: float, storage_limit: float, w: dict[str, float]) -> None:
    met = w["river_used"] + w["from_storage"] + w["groundwater"] + w["shortage"]
    river = w["river_used"] + w["river_to_storage"] + w["river_left"]
    change = w["river_to_storage"] - w["from_storage"]
    if (abs(met - needed) > 0.01 or abs(river - w["river"]) > 0.01
            or abs(stored + change - w["stored"]) > 0.01
            or min(w.values()) < -0.01 or w["stored"] > storage_limit + 0.01):
        raise WaterBalanceError(f"water does not add up: needed {needed}, stored {stored}, {w}")
