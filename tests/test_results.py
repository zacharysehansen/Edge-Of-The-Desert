"""The results of one combination. Expected values come from DESIGN.md section 7 or are worked out by hand."""

import sqlite3

import pytest

from models.build import BuildError, build
from models.choices import Combination
from models.results import RESULTS
from models.rules import load_tests
from models.totals import run

TODAY = Combination("P-5", "none", "none", "today")


def last(population="P-5", economy="none", policy="none", climate="today"):
    return run(Combination(population, economy, policy, climate))[-1].results


def test_todays_conditions_change_nothing():
    for year in run(TODAY):
        for name, r in year.results.items():
            assert r.direction == "no change", name
            if r.status == "number":
                assert (r.low, r.middle, r.high) == (0, 0, 0), name


# River (ticket 06)

def test_wastewater_follows_people_and_their_water():
    # 500,000 people x 73 gallons x 365 / 325,851 = 40,885 acre feet, x 0.61 x 0.62
    r = last("P-1")["river_water"]
    assert r.middle == pytest.approx(15_460, rel=0.005)
    assert r.low < r.middle < r.high
    assert (r.status, r.direction) == ("number", "up")


def test_data_centers_take_recycled_water_that_would_reach_the_river():
    assert last(economy="E-1")["river_water"].middle == pytest.approx(-1_910)


def test_downtown_releases_move_water_along_the_river_but_add_none():
    assert last(policy="W-2")["river_water"].middle == 0


def test_a_higher_price_sends_less_water_to_the_river():
    r = last(policy="W-4")["river_water"]
    assert r.high < 0
    assert r.direction == "down"


def test_june_miles_only_say_up_or_down():
    r = last("P-1")["river_june_miles"]
    assert (r.status, r.direction) == ("direction only", "up")
    assert (r.low, r.middle, r.high) == (None, None, None)
    assert "failed" in r.reason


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
    assert (r.status, r.direction) == ("number", "up" if expected > 0 else "down")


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


def test_homes_alone_leave_wildfire_unclear():
    r = last("P-1")["wildfire"]
    assert (r.status, r.direction, r.middle) == ("direction only", "unclear", None)
    assert "homes" in r.reason.lower()


# Wildlife (ticket 08)

def test_birds_fall_with_paving():
    # 70,500 acres at 34.5 percent paved: 25.6 percent fewer species there, over 279,790 acres:
    # the town, 40,819 acres of new land outside it and 10,000 of farms
    spread = last("P-1")["wildlife"]
    assert spread.middle == pytest.approx(-6.4, abs=0.1)
    # 26,000 acres at 60.2 percent paved: 40.2 percent fewer species there
    assert last("P-2")["wildlife"].middle == pytest.approx(-3.7, abs=0.1)
    assert spread.low < spread.middle < spread.high < 0


def test_open_space_on_old_farms_paves_nothing():
    assert last(economy="E-5")["wildlife"].middle == 0


def test_every_result_is_in_order_and_explained():
    for c in (("P-1", "E-4", "W-4", "dry"), ("none", "E-1", "W-2", "wetter"), ("P-4", "E-3", "W-5", "middle")):
        for year in run(Combination(*c)):
            assert set(year.results) == set(RESULTS)
            for r in year.results.values():
                assert r.reason
                if r.status == "number":
                    assert r.low <= r.middle <= r.high


# The recorded tests and the file

def test_a_number_needs_a_passed_test():
    passed = {t.result for t in load_tests() if t.outcome == "passed"}
    for combination in (("P-1", "E-4", "W-4", "dry"), ("P-1", "none", "none", "today")):
        for name, r in last(*combination).items():
            assert r.status == "direction only" or name in passed


def test_failed_tests_are_recorded_beside_passed_ones(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    con = sqlite3.connect(path)
    got = set(con.execute("SELECT result, outcome FROM tests"))
    con.close()
    for result in ("river_water", "wildfire", "wildlife"):
        assert {(result, "passed"), (result, "failed")} <= got
    assert ("river_june_miles", "failed") in got
    assert ("river_june_miles", "passed") not in got


def test_the_file_holds_what_the_entry_point_returns(tmp_path):
    c = Combination("P-1", "none", "none", "dry")
    path = build(tmp_path / "eod.sqlite", [c])
    con = sqlite3.connect(path)
    got = con.execute("SELECT year, result, low, middle, high, direction, status, reason FROM results").fetchall()
    want = [(y.year, n, r.low, r.middle, r.high, r.direction, r.status, r.reason)
            for y in run(c) for n, r in y.results.items()]
    assert sorted(got, key=str) == sorted(want, key=str)
    con.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("UPDATE results SET middle = 1, low = 1, high = 1 WHERE status = 'direction only'")
    con.close()


def test_a_missing_result_stops_the_build(tmp_path):
    def broken(c, a):
        years = run(c, a)
        years[5].results.pop("wildlife")
        return years
    with pytest.raises(BuildError, match="results"):
        build(tmp_path / "eod.sqlite", [TODAY], run=broken)


# Groundwater near the city (ticket 12)

def test_groundwater_never_shows_a_number_because_its_test_failed():
    for c in (("P-1", "E-2", "W-1", "dry"), ("none", "E-5", "W-3", "wetter")):
        for year in run(Combination(*c)):
            r = year.results["groundwater"]
            assert (r.status, r.low, r.middle, r.high) == ("direction only", None, None, None)


@pytest.mark.parametrize(("choices", "direction"), [
    (("P-5", "none", "W-1", "today"), "down"),  # pumps the city wells instead of using river water
    (("P-5", "none", "none", "dry"), "down"),  # less river water to soak in at Pima Mine Road
    (("P-5", "E-5", "none", "today"), "up"),  # golf courses stop pumping
    (("P-1", "none", "none", "today"), "no change"),  # growth is met from Avra Valley, not the city wells
])
def test_groundwater_near_the_city_follows_pumping_and_recharge(choices, direction):
    assert last(*choices)["groundwater"].direction == direction


# Greenness (ticket 10). Today the fixed area adds up to 58,841:
# 228,971 acres of town x 0.199 + 40,819 of desert x 0.215 + 10,000 of farms x 0.45

@pytest.mark.parametrize(("choices", "percent"), [
    (("P-1", "none", "none", "today"), -3.40),  # 70,500 acres x 0.215 x -13.2 percent
    (("P-2", "none", "none", "today"), -2.38),  # 26,000 acres x 0.215 x -25 percent
    (("P-5", "none", "W-5", "today"), 1.94),  # 3,400 acres of basin x 0.75 x 0.447
    (("P-5", "E-5", "none", "today"), -5.51),  # 10,000 farm acres lose 0.24, 3,370 golf acres lose 0.25
    (("P-5", "none", "none", "dry"), -4.47),  # town 4.44 percent less, desert 6.95 percent less
])
def test_greenness_worked_out_by_hand(choices, percent):
    r = last(*choices)["greenness"]
    assert r.status == "number"
    assert r.middle == pytest.approx(percent, abs=0.05)
    if "E-5" in choices:  # no range was found for the greenness of farms and golf
        assert r.low == r.middle == r.high
    else:
        assert r.low < r.middle < r.high


@pytest.mark.parametrize(("policy", "direction"), [("W-2", "up"), ("W-4", "down")])
def test_releases_and_prices_give_greenness_a_direction_only(policy, direction):
    r = last(policy=policy)["greenness"]
    assert (r.status, r.direction, r.middle) == ("direction only", direction, None)


def test_rain_basins_are_the_only_difference_in_greenness_between_p2_and_p3():
    # 380 acres of basin x 0.75 x 0.447 over 58,841
    gain = last("P-3")["greenness"].middle - last("P-2")["greenness"].middle
    assert gain == pytest.approx(0.22, abs=0.01)


def test_industry_on_old_farms_and_golf_paves_them():
    # 13,370 acres at 85.2 percent paved: 51.8 percent fewer species there, over 279,790 acres
    assert last(economy="E-4")["wildlife"].middle == pytest.approx(-2.5, abs=0.05)


def test_a_range_covers_effects_that_pull_apart():
    # Building takes about 3.4 percent away (2.6 to 4.6) and wetter rain adds about 3 (2.1 to 4.1),
    # so which one wins is not known.
    r = last("P-1", climate="wetter")["greenness"]
    assert r.low < -1 and r.high > 0
    assert r.direction == "unclear"


def test_releases_downtown_wet_more_of_the_river_in_june():
    assert last(policy="W-2")["river_june_miles"].direction == "up"


@pytest.mark.parametrize(("rule", "choices"), [
    ("greenness_building", ("P-1", "none", "none", "today")),
    ("basins", ("P-5", "none", "W-5", "today")),
    ("greenness_rain_town", ("P-5", "none", "none", "dry")),
])
def test_each_rule_needs_its_own_pass(monkeypatch, rule, choices):
    monkeypatch.setattr("models.results.passed", lambda name: name != rule)
    r = last(*choices)["greenness"]
    assert (r.status, r.middle) == ("direction only", None)
    assert last("P-5", "E-5")["greenness"].status == "number"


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
def test_business_land_leaves_greenness_unclear(economy):
    # 2,780 acres x 0.215 over 58,841, for a change of -100 to +63 percent
    r = last(economy=economy)["greenness"]
    assert (r.low, r.high) == pytest.approx((-1.0, 0.6), abs=0.1)
    assert r.direction == "unclear"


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
                for rule in (results._wastewater, results._birds, results._greenness):
                    assert rule(cases[-1]) == pytest.approx(rule(again)), (choices, name, rule.__name__)
