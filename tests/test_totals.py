"""One combination in, its yearly water and land out. Expected values come from DESIGN.md."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations as combinations_of

import pytest

from models.build import every_combination
from models.choices import Combination, load_amounts
from models.ground import avra_delivers
from models.totals import run

SIZES = (7, 6, 6, 3, 4, 2)


def one(population="today", economy="none", policy="none", climate="today", river="144", wells="today"):
    return {y.year: y for y in run(Combination(population, economy, policy, climate, river, wells))}


def test_todays_town_needs_what_the_city_plan_says():
    town = one()
    assert list(town) == list(range(2026, 2101))
    for y in town.values():
        # One Water 2100: 127,000 acre feet in 2100 is 29,000 more than today.
        assert y.water["needed"].middle == pytest.approx(98_000, rel=0.005)
        assert y.water["groundwater"].middle == 7_000
        assert y.water["shortage"].high == 0
        assert y.people == 762_000
        assert y.homes_acres == 0


# Settings

@pytest.mark.parametrize(("river", "y2027", "y2028", "y2029"), [
    ("144", 74_000, 124_000, 144_191),
    ("124", 74_000, 124_000, 124_000),
    ("72", 74_000, 124_000, 72_000),
    ("22", 74_000, 124_000, 22_000),
])
def test_river_water_follows_its_own_setting(river, y2027, y2028, y2029):
    for climate in ("today", "dry"):
        town = one(climate=climate, river=river)
        got = {y: town[y].water["river"].middle for y in town}
        assert got[2026] == 144_191
        assert (got[2027], got[2028], got[2029]) == (y2027, y2028, y2029)
        assert all(got[y] == y2029 for y in range(2029, 2101))


def test_climate_does_not_change_the_water_supply():
    assert one("P-1", climate="dry")[2100].water == one("P-1")[2100].water


def test_there_are_6048_combinations():
    ids = [c.id for c in every_combination()]
    assert len(ids) == len(set(ids)) == 7 * 6 * 6 * 3 * 4 * 2 == 6_048


def test_storage_fills_to_its_limit_and_no_further():
    stored = [y.water["stored"] for y in one().values()]
    assert stored[-1].middle == 3_400_000
    assert max(s.low for s in stored) == 1_700_000  # half the assumed limit
    assert one()[2100].water["river_left"].middle > 0


@pytest.mark.parametrize(("climate", "summer", "winter"), [
    ("today", 0, 0), ("wetter", 14, 18), ("dry", -31, -13),
])
def test_rain_starts_at_today_and_holds_from_2085(climate, summer, winter):
    town = one(climate=climate)
    assert (town[2026].rain_summer, town[2026].rain_winter) == (0, 0)
    for year in range(2085, 2101):
        assert town[year].rain_summer == pytest.approx(summer)
        assert town[year].rain_winter == pytest.approx(winter)


def test_drought_uses_the_drier_number_in_each_season():
    dry = one(climate="dry")
    for year in range(2041, 2051):
        assert dry[year].rain_summer < -5
        assert dry[year].rain_winter == -32
    assert dry[2040].rain_winter > -5
    assert dry[2051].rain_winter > -8


# Population and economy (ticket 04)

@pytest.mark.parametrize(("population", "people", "acres", "basins"), [
    ("none", 185_000, 26_000, 0),
    ("P-1", 500_000, 71_000, 0),
    ("P-2", 500_000, 26_000, 0),
    ("P-3", 500_000, 26_000, 380),
    ("P-4", 250_000, 13_000, 190),
    ("today", 0, 0, 0),
    ("P-5", 0, 0, 0),
])
def test_people_land_and_basins_by_2100(population, people, acres, basins):
    town = one(population)
    assert town[2100].people - 762_000 == pytest.approx(people)
    assert town[2100].homes_acres == pytest.approx(acres, rel=0.01)
    assert town[2100].basin_acres == pytest.approx(basins)
    assert town[2026].people - 762_000 == pytest.approx(people / 75)


def test_compact_homes_with_and_without_basins_differ_only_in_basins():
    for a, b in zip(one("P-2").values(), one("P-3").values(), strict=True):
        assert (a.people, a.homes_acres, a.water) == (b.people, b.homes_acres, b.water)
        assert a.basin_acres < b.basin_acres


def test_half_a_million_people_need_about_63800_acre_feet_more():
    extra = one("P-1")[2100].water["needed"].middle - one()[2100].water["needed"].middle
    assert extra == pytest.approx(63_800, rel=0.001)


def test_business_choices_share_land_and_differ_in_water():
    today, ordinary, efficient = one(), one(economy="E-2"), one(economy="E-3")
    for year in (2026, 2050, 2100):
        assert ordinary[year].business_acres == efficient[year].business_acres
    assert ordinary[2050].business_acres == ordinary[2100].business_acres == 2_780
    base = today[2050].water["needed"].middle
    assert ordinary[2050].water["needed"].middle - base == pytest.approx(1_300, rel=0.03)
    assert efficient[2050].water["needed"].middle - base == pytest.approx(700, rel=0.03)


def test_data_centers_use_recycled_water_and_no_drinking_water():
    today, centers = one(), one(economy="E-1")
    assert centers[2050].water["recycled"].middle == 9_550
    assert centers[2100].business_acres == 2_900
    for year in today:
        assert centers[year].water["needed"] == today[year].water["needed"]


def test_retired_farms_and_golf_are_the_same_in_both_choices():
    today, industry, open_space = one(), one(economy="E-4"), one(economy="E-5")
    for year in industry:
        for name in ("farm_golf_retired", "farm_golf_groundwater_retired"):
            assert industry[year].water[name] == open_space[year].water[name]
        assert industry[year].farm_acres_retired == open_space[year].farm_acres_retired
    assert open_space[2050].farm_acres_retired == 10_000
    assert open_space[2050].water["farm_golf_retired"].middle == pytest.approx(38_400, rel=0.001)
    added = industry[2050].water["needed"].middle - today[2050].water["needed"].middle
    assert added == pytest.approx(3_100)
    assert open_space[2050].water["needed"] == today[2050].water["needed"]


def test_farms_lose_the_same_share_of_river_water_as_the_city_but_not_the_sale():
    farms = one(economy="E-5", river="72")
    today = one(economy="E-5")
    # 10,000 acres x 3.25 x 35 percent is river water; 72,000 is left of 144,191.
    lost = today[2050].water["farm_golf_retired"].middle - farms[2050].water["farm_golf_retired"].middle
    assert lost == pytest.approx(11_375 * (1 - 72_000 / 144_191))
    # In 2027 two of the 25 years have passed. The cut takes part of it, and the water sold back does not count
    uncut = today[2050].water["farm_golf_retired"].middle * 2 / 25
    assert uncut - farms[2027].water["farm_golf_retired"].middle == pytest.approx(11_375 * 2 / 25 * (1 - 124_000 / 144_191))


# Policies and shortages (ticket 05)

def test_storing_half_the_river_water_pumps_more_groundwater():
    policy = one("P-1", policy="W-1")
    for y in policy.values():
        w = y.water
        assert w["groundwater"].high <= 54_000
        if 2029 <= y.year < 2050:  # half its river water, and a little more as growth asks for more than the wells deliver
            assert w["river"].middle / 2 <= w["river_used"].middle <= w["river"].middle * 0.55
    assert policy[2026].water["groundwater"].middle > 7_000
    # At the limit it goes back to river water instead of running short.
    assert policy[2100].water["river_used"].middle > 144_191 / 2
    assert policy[2100].water["shortage"].high == 0


def test_downtown_releases_rise_to_the_permit_with_recycled_water():
    town = one(policy="W-2")
    assert all(y.water["recycled"].middle == 2_850 for y in town.values())
    assert town[2100].water["needed"] == one()[2100].water["needed"]


def test_capped_pumping_shows_a_shortage_instead_of_more_groundwater():
    capped = one("P-1", policy="W-3", river="72")
    free = one("P-1", river="72")
    assert max(y.water["groundwater"].high for y in capped.values()) == 7_000
    assert free[2100].water["groundwater"].middle > 7_000
    assert capped[2100].water["shortage"].middle > free[2100].water["shortage"].middle


def test_new_wells_deliver_more_and_may_pass_the_legal_limit_but_still_run_short():
    now, drilled = one("P-1", river="22")[2100].water, one("P-1", river="22", wells="valley")[2100].water
    assert drilled["groundwater_avra"].middle > 2 * now["groundwater_avra"].middle
    assert now["groundwater_over"].high == 0 < drilled["groundwater_over"].middle
    assert drilled["groundwater_over"].middle == pytest.approx(drilled["groundwater"].middle - 54_000)
    assert 0 < drilled["shortage"].middle < now["shortage"].middle
    assert drilled["groundwater_city"] == now["groundwater_city"]


def test_wells_deliver_what_the_states_model_delivers():
    # 47,000 asked of today's wells gave 25,900 on average over 75 years, and of wells over the whole valley 38,100
    assert avra_delivers(47_000, False) == pytest.approx(25_900, rel=0.02)
    assert avra_delivers(47_000, True) == pytest.approx(38_100, rel=0.02)
    assert avra_delivers(5_000, False) < 5_000 and avra_delivers(0, True) == 0
    assert avra_delivers(500_000, True) == avra_delivers(130_000, True)


def test_stored_river_water_raises_the_water_table_under_avra_valley_and_cuts_lower_it():
    levels = [one(river=r)[2100].results["avra_groundwater"].middle for r in ("144", "72", "22")]
    assert levels[0] > 0 > levels[1] > levels[2]
    assert max(y.results["avra_groundwater"].high or 0 for y in one().values()) == 212  # the land


def test_the_promise_not_to_pump_more_is_kept_when_the_town_is_short():
    kept, stops = one("P-1", policy="W-3", river="22", wells="valley"), one("P-1", policy="W-3", river="22")
    assert all(kept[y].water == stops[y].water for y in stops)


def test_storing_river_water_uses_the_rest_of_it_before_pumping_past_the_limit():
    w = one("P-1", policy="W-1", river="22", wells="valley")[2100].water
    assert w["river_used"].middle == 22_000 and w["groundwater_over"].middle > 0


def test_price_lowers_home_use_by_the_tested_amount_over_25_years():
    today, priced = one(), one(policy="W-4")
    home_use = 762_000 * 74 * 365 / 325_851
    for year, share in ((2030, 5 / 25), (2050, 1), (2100, 1)):
        cut = today[year].water["needed"].middle - priced[year].water["needed"].middle
        assert cut == pytest.approx(0.07 * share * home_use)


def test_basins_reach_todays_streets_bit_by_bit():
    town = one(policy="W-5")
    assert town[2100].basin_acres == pytest.approx(3_400)
    assert town[2063].basin_acres == pytest.approx(3_400 * 38 / 75)
    assert town[2100].water == one()[2100].water


# Every combination

@pytest.fixture(scope="module")
def everything():
    """One in every thirteen of the 6,048, which reaches every pair of choices. The full build runs them all."""
    combinations = [*every_combination()[::13], Combination("today", "none", "none", "today")]
    for i, j in combinations_of(range(6), 2):
        assert len({(c.id.split("/")[i], c.id.split("/")[j]) for c in combinations}) == SIZES[i] * SIZES[j]
    with ProcessPoolExecutor(8) as pool:
        return dict(zip(combinations, pool.map(run, combinations, chunksize=4), strict=True))


def test_limits_hold_and_ranges_are_in_order_everywhere(everything):
    for c, years in everything.items():
        limit = 7_000 if c.policy == "W-3" else 54_000
        for y in years:
            if c.wells == "today" or c.policy == "W-3":
                assert y.water["groundwater"].high <= limit and y.water["groundwater_over"].high == 0, c.id
            assert 0 <= y.water["stored"].low <= y.water["stored"].high <= 5_100_000, c.id
            assert all(r.low <= r.middle <= r.high for r in y.water.values()), c.id


def test_no_choice_at_all_changes_nothing_from_todays_conditions(everything):
    first, *rest = everything[Combination("today", "none", "none", "today")]
    for y in rest:
        assert (y.people, y.homes_acres, y.business_acres, y.basin_acres, y.farm_acres_retired,
                y.rain_summer, y.rain_winter) == (762_000, 0, 0, 0, 0, 0, 0)
        assert y.water["needed"] == first.water["needed"]
        assert y.water["groundwater"] == first.water["groundwater"]


def test_industry_builds_on_the_retired_farms_and_open_space_does_not():
    industry, open_space = one(economy="E-4")[2100], one(economy="E-5")[2100]
    assert industry.farm_acres_built == industry.farm_acres_retired == 10_000
    assert open_space.farm_acres_built == 0


def test_drought_years_come_from_the_amounts():
    amounts = load_amounts()
    later = replace(amounts["drought_first_year"], value=2045, low=2045, high=2045)
    town = {y.year: y for y in run(Combination("today", "none", "none", "dry"),
                                   {**amounts, "drought_first_year": later})}
    assert town[2044].rain_winter > -32
    assert town[2045].rain_winter == -32


# Where the pumping happens (audit, December 24, 2026)

def test_shortage_pumping_comes_from_avra_valley_not_the_city_wells():
    """The city plan draws on the Avra Valley aquifer when river water is short."""
    w = one("P-1", river="72")[2100].water
    share = w["needed"].middle / (762_000 * 115 * 365 / 325_851)  # needed then over needed today
    city = 7_000 + 7_000 * (share - 1) * 0.55  # the wells deliver 0.55 of anything extra
    assert w["groundwater_city"].middle == pytest.approx(city)
    # The town asks Avra Valley for the rest of the 54,000, and the wells deliver about 25,000 of it
    assert w["groundwater_avra"].middle == pytest.approx(avra_delivers(54_000 - city, False))
    assert w["groundwater_avra"].middle == pytest.approx(25_100, rel=0.02)


def test_storing_river_water_pumps_the_city_wells_as_far_as_they_deliver():
    w = one("P-1", policy="W-1")[2060].water
    assert w["groundwater_city"].middle == pytest.approx(7_000 + (30_474 - 7_000) * 0.55)
    assert w["groundwater_avra"].middle > 0


def test_city_and_avra_pumping_add_up_everywhere(everything):
    for c, years in everything.items():
        for y in years:
            both = y.water["groundwater_city"].middle + y.water["groundwater_avra"].middle
            assert both == pytest.approx(y.water["groundwater"].middle), c.id


def test_no_extra_pumping_while_river_water_goes_unused(everything):
    for c, years in everything.items():
        for y in years:
            if y.water["river_left"].middle > 0.01:
                usual = 7_000 * max(1, y.water["needed"].middle / (762_000 * 115 * 365 / 325_851))
                assert y.water["groundwater"].middle <= usual + 0.01, (c.id, y.year)
