"""The results of one combination. Expected values come from DESIGN.md section 7 or are worked out by hand."""

import sqlite3

import pytest

from models.build import BuildError, build
from models.choices import Combination, load_amounts
from models.extra import EXTRA_RUNS
from models.results import RESULTS
from models.rules import load_tests
from models.totals import run

TODAY = Combination("P-5", "none", "none", "today")
# P-5 has new green space. Without it, P-5 is today's town.
BARE = next(r for r in EXTRA_RUNS if r.name == "without new green space").change(load_amounts())


def last(population="P-5", economy="none", policy="none", climate="today"):
    return run(Combination(population, economy, policy, climate), BARE)[-1].results


def test_todays_conditions_change_nothing():
    for year in run(TODAY, BARE):
        for name, r in year.results.items():
            assert r.direction == "no change", name
            assert (r.low, r.middle, r.high) == (0, 0, 0), name
            assert not r.sure


def test_green_space_in_place_of_pavement():
    # 2,000 acres from 0.131 to 0.215 over 58,867. Desert birds: 0.918 to the power 10 is 0.425, so 0.575 x 2,000 acres
    # over 279,910, less 0.02 for greenness
    r = run(TODAY)[-1].results
    assert r["greenness"].middle == pytest.approx(0.285, abs=0.005)
    assert r["desert_birds"].middle == pytest.approx(0.39, abs=0.02)
    assert r["greenness"].status == r["wildlife"].status == "estimate"
    assert r["groundwater"].middle == r["river_water"].middle == r["wildfire"].middle == 0


# River (ticket 06)

def test_wastewater_follows_people_and_their_water():
    # 500,000 people x 73 gallons x 365 / 325,851 = 40,885 acre feet, x 0.61 x 0.62
    r = last("P-1")["river_water"]
    assert r.middle == pytest.approx(15_460, rel=0.005)
    assert r.low < r.middle < r.high
    assert (r.status, r.direction) == ("strong", "up")


def test_data_centers_take_recycled_water_that_would_reach_the_river():
    assert last(economy="E-1")["river_water"].middle == pytest.approx(-9_550)


def test_downtown_releases_move_water_along_the_river_but_add_none():
    assert last(policy="W-2")["river_water"].middle == 0


def test_a_higher_price_sends_less_water_to_the_river():
    r = last(policy="W-4")["river_water"]
    assert r.high < 0
    assert r.direction == "down"


def test_june_miles_follow_the_wastewater():
    # 15,460 acre feet a year is 21.4 cubic feet per second, x 0.43 miles
    r = last("P-1")["river_june_miles"]
    assert r.middle == pytest.approx(9.2, abs=0.1)
    assert (r.status, r.direction, r.sure) == ("estimate", "up", True)


@pytest.mark.parametrize("climate, expected", [
    # 11,878 acre feet x (1 - 0.31)^2.8 and 5,755 x (1 - 0.13)^2.96, less today's 17,633
    ("dry", 11_878 * (0.69 ** 2.8 - 1) + 5_755 * (0.87 ** 2.96 - 1)),
    ("middle", 11_878 * (0.93 ** 2.8 - 1) + 5_755 * (0.89 ** 2.96 - 1)),
    ("wetter", 11_878 * (1.14 ** 2.8 - 1) + 5_755 * (1.18 ** 2.96 - 1)),
])
def test_storm_water_follows_the_rain(climate, expected):
    r = last(climate=climate)["river_water"]
    assert r.middle == pytest.approx(expected, rel=1e-6)
    assert r.low < r.middle < r.high
    assert (r.status, r.direction) == ("strong", "up" if expected > 0 else "down")


def test_storm_water_adds_to_wastewater():
    both, people, rain = (last(p, climate=c)["river_water"].middle for p, c in
                          (("P-1", "dry"), ("P-1", "today"), ("P-5", "dry")))
    assert both == pytest.approx(people + rain)


def test_june_miles_follow_wastewater_and_not_storms():
    assert last(climate="dry")["river_june_miles"].direction == "no change"


# Wildfire (ticket 07)

# The ends come from random resampling. Over 12 seeds of 1,000 draws they moved by up to 3 points,
# and the top of the wetter range by 10 (119 to 140).
@pytest.mark.parametrize(("climate", "low", "middle", "high", "high_moves"), [
    ("dry", -68, -44, -30, 3), ("middle", -36, -23, -13, 3), ("wetter", 29, 60, 129, 10),
])
def test_fires_follow_rain(climate, low, middle, high, high_moves):
    r = last(climate=climate)["wildfire"]
    assert r.middle == pytest.approx(middle, abs=1)
    assert r.low == pytest.approx(low, abs=3)
    assert r.high == pytest.approx(high, abs=high_moves)


def test_built_land_no_longer_burns():
    # 70,500 acres x 0.045 percent for each 1,000
    r = last("P-1")["wildfire"]
    assert r.middle == pytest.approx(-3.17, abs=0.01)
    assert (r.status, r.direction) == ("estimate", "down")


def test_retired_farms_and_golf_can_burn():
    # 13,370 acres x 0.045 percent for each 1,000
    assert last(economy="E-5")["wildfire"].middle == pytest.approx(0.60, abs=0.01)


def test_rain_and_land_both_count_in_wildfire():
    both, land, rain = (last(p, climate=c)["wildfire"].middle for p, c in (("P-1", "dry"), ("P-1", "today"), ("P-5", "dry")))
    assert 1 + both / 100 == pytest.approx((1 + land / 100) * (1 + rain / 100))


# Wildlife (ticket 08)

def test_native_birds_follow_paving_and_greenness():
    # 0.985 to the power 3.45 is 0.949, over 70,500 of 279,910 acres, is -1.28 percent
    # and 3.40 percent of 0.199 is 0.0068 less greenness: 1.167 to the power -0.068 is -1.04 percent
    r = last("P-1")["wildlife"]
    assert r.middle == pytest.approx(-2.31, abs=0.03)
    assert r.high < 0 and r.status == "strong"
    # 5.51 percent of 0.199 is 0.0110: 1.167 to the power -0.110
    assert last(economy="E-5")["wildlife"].middle == pytest.approx(-1.68, abs=0.03)


@pytest.mark.parametrize(("climate", "middle"), [("dry", 61), ("middle", 55), ("wetter", 58)])
def test_large_fires_follow_heat(climate, middle):
    r = last(climate=climate)["large_fires"]
    assert r.middle == pytest.approx(middle, abs=0.5)
    assert r.low > 10 and r.status == "strong"
    years = [y.results["large_fires"].middle for y in run(Combination("P-5", "none", "none", climate))]
    assert years[0] == 0 and years[60] == years[-1]


def test_a_damaged_large_fire_file_is_refused(tmp_path):
    import json

    from models.choices import LARGE_FIRES_FILE, AmountError, load_large_fires
    good = json.loads(LARGE_FIRES_FILE.read_text())["path"]
    for damage in ({"middle": good["dry"]["middle"][:40]}, {"middle": [float("nan")] * 61}):
        bad = tmp_path / "fires.json"
        bad.write_text(json.dumps({"path": {**good, "dry": {**good["dry"], **damage}}}))
        with pytest.raises((AmountError, ValueError)):
            load_large_fires(bad)


def test_desert_birds_fall_with_paving():
    # 70,500 acres at 34.5 percent paved: 25.6 percent fewer species there, over 279,790 acres:
    # the town, 40,819 acres of new land outside it and 10,000 of farms
    # and the 3.40 percent less greenness gives back 0.24 percent
    spread = last("P-1")["desert_birds"]
    assert spread.middle == pytest.approx(-6.2, abs=0.05)
    # 26,000 acres at 60.2 percent paved: 40.2 percent fewer species there
    assert last("P-2")["desert_birds"].middle == pytest.approx(-3.57, abs=0.05)
    assert spread.low < spread.middle < spread.high < 0


def test_open_space_changes_desert_birds_only_through_greenness():
    # greenness falls 5.51 percent of 0.199, which is 0.011: x -3.6 percent for each 0.1
    r = last(economy="E-5")["desert_birds"]
    assert r.middle == pytest.approx(0.39, abs=0.02)
    assert not r.sure


def test_new_business_water_reaches_the_river_too():
    # 2,780 acres x 0.46 acre feet x 0.61 x 0.62
    r = last(economy="E-2")["river_water"]
    assert r.middle == pytest.approx(484, abs=2)
    assert r.status == "estimate"


def test_every_result_is_in_order_and_explained():
    for c in (("P-1", "E-4", "W-4", "dry"), ("none", "E-1", "W-2", "wetter"), ("P-4", "E-3", "W-5", "middle")):
        for year in run(Combination(*c)):
            assert set(year.results) == set(RESULTS)
            for r in year.results.values():
                assert r.reason
                assert r.low <= r.middle <= r.high


# The recorded tests and the file

def test_a_grade_needs_a_test_with_that_grade():
    supported = {t.result for t in load_tests() if t.outcome != "not supported"}
    supported |= {"desert_birds"}  # its tests are listed under wildlife
    for combination in (("P-1", "E-4", "W-4", "dry"), ("P-1", "none", "none", "today")):
        for name, r in last(*combination).items():
            assert r.status == "estimate" or name in supported


@pytest.mark.parametrize("choices", [("P-5", "none", "W-2", "today"), ("P-5", "none", "W-5", "today")])
def test_a_zero_the_rule_cannot_see_is_an_estimate_and_says_so(choices):
    r = last(*choices)["wildfire"]
    assert (r.middle, r.direction, r.status, r.sure) == (0, "no change", "estimate", False)
    assert "nothing in these choices is in the rule" in r.reason


def test_failed_tests_are_recorded_beside_passed_ones(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    con = sqlite3.connect(path)
    got = set(con.execute("SELECT result, outcome FROM tests"))
    con.close()
    for result in ("river_water", "wildfire", "wildlife"):
        assert {(result, "strong"), (result, "not supported")} <= got
    assert {o for r, o in got if r == "river_june_miles"} == {"not supported"}


def test_the_file_holds_what_the_entry_point_returns(tmp_path):
    c = Combination("P-1", "none", "none", "dry")
    path = build(tmp_path / "eod.sqlite", [c])
    con = sqlite3.connect(path)
    got = con.execute("SELECT year, result, low, middle, high, direction, sure, status, reason FROM results").fetchall()
    want = [(y.year, n, r.low, r.middle, r.high, r.direction, int(r.sure), r.status, r.reason)
            for y in run(c) for n, r in y.results.items()]
    assert sorted(got, key=str) == sorted(want, key=str)
    con.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("UPDATE results SET direction = 'up' WHERE middle < 0")
    con.close()


def test_a_missing_result_stops_the_build(tmp_path):
    def broken(c, a):
        years = run(c, a)
        years[5].results.pop("wildlife")
        return years
    with pytest.raises(BuildError, match="results"):
        build(tmp_path / "eod.sqlite", [TODAY], run=broken)


# Groundwater near the city (ticket 12)

@pytest.mark.parametrize(("choices", "status"), [
    (("P-1", "E-2", "W-1", "dry"), "estimate"),  # how city pumping follows demand is not supported
    (("P-5", "none", "W-5", "today"), "estimate"),  # soaking in from basins was not measured
    (("P-5", "E-5", "none", "today"), "likely"),
    (("P-5", "none", "none", "dry"), "likely"),
])
def test_groundwater_is_never_strong(choices, status):
    assert last(*choices)["groundwater"].status == status


def test_extra_pumping_lowers_the_first_year():
    # In 2026 the town needs 99,009 acre feet and may take half of 144,191 from the river. The other 26,913 is pumped,
    # 19,913 more than today, of which the city wells deliver 0.55. The state's model gives 0.62 feet in the first year
    # for each 10,000.
    r = run(Combination("P-1", "none", "W-1", "today"))[0].results["groundwater"]
    assert r.middle == pytest.approx(-0.68, abs=0.02)
    assert "only about half" in r.reason


@pytest.mark.parametrize(("choices", "feet"), [
    (("P-1", "none", "none", "today"), -1.1),
    (("P-5", "E-5", "none", "today"), 11.9),
    (("P-5", "none", "none", "dry"), -31.7),
    (("P-1", "E-4", "W-4", "middle"), 1.9),
    (("P-4", "E-2", "W-2", "wetter"), 15.7),
    (("none", "none", "W-1", "today"), -12.8),
    (("P-5", "none", "W-5", "today"), 7.2),
])
def test_groundwater_matches_whole_runs_of_the_states_model(choices, feet):
    """The feet are from running each whole combination in ADWR's model (rule_tests/groundwater_response.py)."""
    assert last(*choices)["groundwater"].middle == pytest.approx(feet, abs=2.1)


def test_a_damaged_groundwater_file_is_refused(tmp_path):
    import json

    from models.ground import RESPONSE_FILE, load_response
    good = json.loads(RESPONSE_FILE.read_text())["feet"]
    for damage in ({"golf": good["golf"][:40]}, {"golf": [float("nan")] * 75}):
        bad = tmp_path / "answers.json"
        bad.write_text(json.dumps({"feet": {**good, **damage}}))
        with pytest.raises(ValueError, match="groundwater answers"):
            load_response(bad)


@pytest.mark.parametrize(("choices", "direction"), [
    (("P-5", "none", "W-1", "today"), "down"),  # pumps the city wells instead of using river water
    (("P-5", "none", "none", "dry"), "down"),  # less recharge from rain
    (("P-5", "none", "none", "wetter"), "up"),
    (("P-5", "E-5", "none", "today"), "up"),  # golf courses stop pumping
    (("P-1", "none", "none", "today"), "down"),  # the city wells keep their share of a larger supply
    (("P-1", "none", "W-3", "today"), "up"),  # W-3 holds them, and the new homes' wastewater soaks in
])
def test_groundwater_near_the_city_follows_pumping_and_recharge(choices, direction):
    assert last(*choices)["groundwater"].direction == direction


# Greenness (ticket 10). Today the fixed area adds up to 58,867:
# 228,971 acres of town x 0.199 + 40,939 of desert x 0.215 + 10,000 of farms x 0.45

@pytest.mark.parametrize(("choices", "percent"), [
    (("P-1", "none", "none", "today"), -3.40),  # 70,500 acres x 0.215 x -13.2 percent
    (("P-2", "none", "none", "today"), -2.38),  # 26,000 acres x 0.215 x -25 percent
    (("P-5", "none", "W-5", "today"), 1.94),  # 3,400 acres of basin x 0.75 x 0.447
    (("P-5", "E-5", "none", "today"), -5.51),  # 10,000 farm acres lose 0.24, 3,370 golf acres lose 0.25
    (("P-5", "none", "none", "dry"), -4.47),  # town 4.44 percent less, desert 6.95 percent less
])
def test_greenness_worked_out_by_hand(choices, percent):
    r = last(*choices)["greenness"]
    # No farm or golf course was followed as it closed
    assert r.status == ("estimate" if "E-5" in choices else "likely" if "dry" in choices else "strong")
    assert r.middle == pytest.approx(percent, abs=0.05)
    if "E-5" in choices:  # no range was found for the greenness of farms and golf
        assert r.low == r.middle == r.high
    else:
        assert r.low < r.middle < r.high


def test_releases_and_prices_change_greenness_a_little():
    # 50 acres x 0.0175 over 58,841. And 4,421 acre feet less on 228,971 acres with 1.27 feet of rain
    # is 1.52 percent less water x 0.192, over a town that holds 45,565 of the 58,841.
    release, price = last(policy="W-2")["greenness"], last(policy="W-4")["greenness"]
    assert release.middle == pytest.approx(0.0015, abs=0.0001)
    assert price.middle == pytest.approx(-0.226, abs=0.005)
    assert release.status == price.status == "estimate"


def test_rain_basins_are_the_only_difference_in_greenness_between_p2_and_p3():
    # 380 acres of basin x 0.75 x 0.447 over 58,841
    gain = last("P-3")["greenness"].middle - last("P-2")["greenness"].middle
    assert gain == pytest.approx(0.22, abs=0.01)


def test_industry_on_old_farms_and_golf_paves_them():
    # 13,370 acres at 85.2 percent paved: 51.8 percent fewer species there, over 279,790 acres, is -2.48 percent,
    # and 6.0 percent less greenness gives back 0.43
    assert last(economy="E-4")["desert_birds"].middle == pytest.approx(-2.05, abs=0.03)


def test_a_range_covers_effects_that_pull_apart():
    # Building takes about 3.4 percent away (2.6 to 4.6) and wetter rain adds about 3 (2.1 to 4.1),
    # so which one wins is not known.
    r = last("P-1", climate="wetter")["greenness"]
    assert r.low < -1 and r.high > 0
    assert (r.direction, r.sure) == ("down", False)


def test_releases_downtown_wet_more_of_the_river_in_june():
    assert last(policy="W-2")["river_june_miles"].direction == "up"


HOMES, BASINS = ("P-1", "none", "none", "today"), ("P-5", "none", "W-5", "today")


@pytest.mark.parametrize(("rule", "choices", "other"), [
    ("greenness_building", HOMES, BASINS),
    ("basins", BASINS, HOMES),
    ("greenness_rain_town", ("P-5", "none", "none", "dry"), HOMES),
])
def test_each_rule_needs_its_own_pass(monkeypatch, rule, choices, other):
    monkeypatch.setattr("models.results.grade", lambda name: "not supported" if name == rule else "strong")
    r = last(*choices)["greenness"]
    assert r.status == "estimate"
    assert last(*other)["greenness"].status == "strong"


def test_a_damaged_fire_rule_is_refused(tmp_path):
    import json

    from models.results import FIRE_RULE_FILE, load_fire_rule
    good = json.loads(FIRE_RULE_FILE.read_text())
    for damage in ({"winter_mm": good["winter_mm"][:23]}, {"draws": good["draws"][:5]},
                   {"fit": [float("nan"), 1, 1]}):
        bad = tmp_path / "rule.json"
        bad.write_text(json.dumps({**good, **damage}))
        with pytest.raises(ValueError, match="fire rule"):
            load_fire_rule(bad)


@pytest.mark.parametrize("economy", ["E-2", "E-3"])
def test_business_land_leaves_greenness_unsure(economy):
    # 2,780 acres x 0.215 over 58,841, for a change of -100 to +63 percent
    r = last(economy=economy)["greenness"]
    assert (r.low, r.high) == pytest.approx((-1.0, 0.6), abs=0.1)
    assert (r.direction, r.sure) == ("down", False)


def test_every_uncertain_amount_reaches_the_ranges():
    """Moving one amount inside the ranges gives the same as running everything again with it moved."""
    from dataclasses import replace

    from models import results, totals
    from models.choices import load_amounts
    amounts = load_amounts()
    for choices in (("none", "E-2", "W-5", "dry"), ("P-1", "E-4", "W-4", "wetter"), ("P-4", "E-1", "W-2", "middle")):
        c = Combination(*choices)
        middle = [y["case"] for y in totals._run_case(c, totals._at(amounts, "middle"))]
        moved = totals._moved(c, amounts, middle)
        for name, ends in moved.items():
            for value, cases in zip((amounts[name].low, amounts[name].high), ends, strict=True):
                fixed = {**amounts, name: replace(amounts[name], value=value, low=value, high=value)}
                again = totals._run_case(c, totals._at(fixed, "middle"))[-1]["case"]
                for rule in (results.wastewater, results._birds, results._greenness, results._june_miles,
                             results._fire_land, lambda case: case.level):
                    assert rule(cases[-1]) == pytest.approx(rule(again)), (choices, name)
