"""The results of one combination. Expected values are worked out by hand from the amounts or come from ADWR's model."""

import json
import sqlite3
from dataclasses import replace

import pytest

from models import results, totals
from models.build import BuildError, build
from models.choices import LARGE_FIRES_FILE, AmountError, Combination, load_amounts, load_large_fires
from models.ground import RESPONSE_FILE, load_response
from models.results import FIRE_RULE_FILE, LITTLE_CHANGE, RESULTS, Range, Spread, load_fire_rule, make_result
from models.summary import combination, effect
from models.totals import run

TODAY = Combination("today", "none", "none", "today")


def last(population="today", economy="none", policy="none", climate="today", river="144"):
    return run(Combination(population, economy, policy, climate, river))[-1].results


# Labels: the rules in DESIGN_NOTES.md, how a label is given

def label(low, middle, high, rules=("fires_rain",), name="greenness", **more):
    moves = more.pop("moves", {})
    return make_result(name, rules, Spread(Range(low, middle, high), moves), "reason", {"guess"}, **more)


@pytest.mark.parametrize(("numbers", "want"), [
    ((6, 8, 10), "up"), ((-10, -8, -6), "down"), ((-1, 8, 10), "leans up"), ((-10, -8, 1), "leans down"),
    ((3, 4, 4.9), "little change"),
    ((3, 4.9, 6), "leans up"), ((-6, 0, 1), "leans down"),
    ((-6, 1, 7), "leans up"), ((-7, 1, 6), "leans down"), ((0, 0, 0), "not connected"),
])
def test_labels(numbers, want):
    assert label(*numbers).label == want


def test_no_number_without_evidence():
    for r in (label(6, 8, 10, rules=("fires_homes",)), label(6, 8, 10, rules=())):
        assert (r.label, r.evidence, r.low, r.middle, r.high) == ("leans up", "direction only", None, None, None)


@pytest.mark.parametrize(("untested", "want"), [
    (0.5, "little change"), (-2, "leans down"), (8, "leans up"), (0, "not connected")])
def test_an_untested_part_alone_never_gets_a_number(untested, want):
    r = label(0, 0, 0, untested=untested)
    assert (r.label, r.middle) == (want, None)


@pytest.mark.parametrize(("numbers", "untested", "want"), [
    ((-4.5, -4, -3), -2, "leans down"),  # with it the middle passes the limit
    ((-4.5, -4, -3), -0.2, "little change"), ((-8, -6, -5.5), 3, "leans down"), ((-8, -6, -5.5), -3, "down")])
def test_an_untested_part_is_left_out_and_only_makes_the_label_lean(numbers, untested, want):
    r = label(*numbers, untested=untested)
    assert (r.label, r.low, r.middle, r.high) == (want, *numbers)


def test_a_number_that_mostly_rests_on_a_guess_is_not_given():
    assert label(1, 8, 15, moves={"guess": 9}).middle is None
    assert label(1, 8, 15, moves={"guess": 7}).middle == 8  # it moves the number by less than its size
    assert label(-1, 1, 3, moves={"guess": 4}).label == "little change"  # it cannot reach the limit of 5
    named = label(1, 8, 15, moves={"guess": 7, "seen": 3})
    assert named.inputs == "guess"


def test_water_that_only_adds_up_keeps_its_number_and_names_the_guess():
    r = label(-1, 2_000, 9_000, rules=(), name="river_water", adds_up=True, moves={"guess": 5_000})
    assert (r.label, r.evidence, r.middle, r.inputs) == ("leans up", "adds up water", 2_000, "guess")


def test_a_part_left_out_widens_the_range_or_takes_the_number_away():
    r = label(4_000, 5_000, 6_000, rules=(), name="river_water", adds_up=True, left_out=-1_500)
    assert (r.label, r.low, r.high) == ("up", 2_500, 6_000)
    assert label(4_000, 5_000, 6_000, rules=(), name="river_water", adds_up=True, left_out=-7_000).label == "leans down"


def test_a_grade_is_the_lowest_of_its_rules():
    assert label(6, 8, 10, rules=("fires_rain", "recharge_rain")).evidence == "likely"
    assert label(6, 8, 10, rules=("fires_rain", "birds_rain")).evidence == "strong"


def test_todays_town_changes_nothing_but_the_water_it_stores():
    for year in run(TODAY):
        for name, r in year.results.items():
            if name == "cap_used":  # only the cut of 2027 reaches it
                assert r.label == ("down" if year.year == 2027 else "little change")
            elif name in ("stored", "groundwater", "avra_groundwater"):  # these follow the water it stores
                assert r.label != "not connected"
            else:
                assert (r.label, r.middle) == ("not connected", None), name
        assert year.local == []


def test_every_result_has_a_label_and_a_reason_in_every_year():
    for c in (("P-1", "E-4", "W-4", "dry", "72"), ("none", "E-1", "W-2", "wetter", "22"),
              ("P-4", "E-3", "W-5", "today", "124")):
        for year in run(Combination(*c)):
            assert set(year.results) == set(RESULTS)
            for name, r in [*year.results.items(), *((q.name, q.result) for q in year.local)]:
                assert r.label in results.LABELS and r.evidence in results.EVIDENCE and r.reason
                assert (r.middle is None) == (r.evidence == "direction only")
                if r.middle is not None:
                    assert r.low <= r.middle <= r.high
                    if r.label in ("up", "down", "little change"):
                        assert (r.label == "little change") == (abs(r.middle) < LITTLE_CHANGE[name])


def test_a_result_that_starts_later_is_little_change_until_then():
    years = run(Combination("today", "none", "none", "dry"))
    assert years[0].results["large_fires"].label == "little change"
    assert years[0].results["wildfire"].label == "little change"
    assert years[-1].results["wildfire"].label == "down"


# Water supply

def test_less_river_water_is_used_and_storage_runs_out():
    # 98,157 acre feet needed less 7,000 of groundwater is 91,157 today. At 72,000 all of it is used
    r = last(river="72")
    assert r["cap_used"].middle == pytest.approx(72_000 - 91_158, abs=5)
    assert (r["cap_used"].label, r["stored"].middle) == ("down", -500_000)
    # 91,158 less 72,000 is 19,158 from Avra Valley, and today's wells deliver about 16,900 of it
    assert (r["shortage"].label, r["shortage"].low) == ("leans up", 0)
    assert r["shortage"].middle == pytest.approx(2_300, rel=0.02)


def test_storing_river_water_first_gives_groundwater_no_number():
    for where in ("groundwater", "avra_groundwater"):  # our rule missed the state's model there
        assert last("P-1", policy="W-1", river="22")[where].middle is None


def test_growth_runs_short_at_72_000():
    r = last("P-1", river="72")["shortage"]
    # needs 762,000 x 115 + 500,000 x (73 + 41) gallons a day. 72,000 is river water, city wells give 9,500, and
    # Avra Valley 25,500 of the 44,500 asked of it
    need = (762_000 * 115 + 500_000 * 114) * 365 / 325_851
    assert r.middle == pytest.approx(need - 72_000 - 9_500 - 25_500, rel=0.01)
    assert "new_home_use_spread_out" in r.inputs


# River

def test_wastewater_follows_people_and_their_water():
    # 500,000 people x 73 gallons x 365 / 325,851 = 40,885 acre feet, x 0.61 x 0.63
    r = last("P-1")["river_water"]
    assert r.middle == pytest.approx(15_712, rel=0.001)
    assert (r.label, r.evidence, r.inputs) == ("up", "adds up water", "new_home_use_spread_out")


def test_business_water_reaches_the_river_by_an_assumed_share():
    # 2,780 acres x 0.46 acre feet x 0.25 x 0.63
    r = last(economy="E-2")["river_water"]
    assert (r.low, r.middle, r.high) == pytest.approx((0, 201.4, 402.8), abs=0.5)
    assert (r.label, r.inputs) == ("little change", "business_wastewater_share")


def test_data_centers_take_recycled_water_that_would_reach_the_river():
    assert last(economy="E-1")["river_water"].middle == pytest.approx(-9_550)


def test_downtown_releases_move_water_along_the_river_but_add_none():
    r = last(policy="W-2")["river_water"]
    assert r.label == "not connected" and "only moves it" in r.reason


def test_a_higher_price_sends_less_water_to_the_river():
    assert last(policy="W-4")["river_water"].label == "down"


def test_basins_keep_an_unknown_amount_of_storm_water():
    r = last(policy="W-5")["river_water"]
    assert (r.label, r.middle) == ("leans down", None)


@pytest.mark.parametrize(("climate", "expected"), [
    # 11,878 acre feet x (1 - 0.31)^2.8 and 5,755 x (1 - 0.13)^2.96, less today's 17,633
    ("dry", 11_878 * (0.69 ** 2.8 - 1) + 5_755 * (0.87 ** 2.96 - 1)),
    ("wetter", 11_878 * (1.14 ** 2.8 - 1) + 5_755 * (1.18 ** 2.96 - 1)),
])
def test_storm_water_follows_the_rain(climate, expected):
    r = last(climate=climate)["river_water"]
    assert r.middle == pytest.approx(expected, rel=1e-6)
    assert r.label == ("up" if expected > 0 else "down")


def test_storm_water_adds_to_wastewater():
    both, people, rain = (last(p, climate=c)["river_water"].middle for p, c in
                          (("P-1", "dry"), ("P-1", "today"), ("today", "dry")))
    assert both == pytest.approx(people + rain)


# Fires. The ends come from random resampling. Over 12 seeds of 1,000 draws they moved by up to 3 points,
# and the top of the wetter range by 10 (119 to 140).

@pytest.mark.parametrize(("climate", "label_", "low", "middle", "high", "high_moves"), [
    ("dry", "down", -68, -44, -30, 3), ("wetter", "up", 29, 60, 129, 10),
])
def test_fires_near_town_follow_rain(climate, label_, low, middle, high, high_moves):
    r = last(climate=climate)["wildfire"]
    assert r.label == label_
    assert r.middle == pytest.approx(middle, abs=1)
    assert r.low == pytest.approx(low, abs=3)
    assert r.high == pytest.approx(high, abs=high_moves)


@pytest.mark.parametrize(("choices", "want"), [
    ({"population": "P-1"}, "leans up"), ({"economy": "E-2"}, "leans up"), ({"economy": "E-5"}, "leans up"),
    ({"economy": "E-4"}, "not connected"),  # industry covers the farms
    ({"policy": "W-1"}, "not connected"), ({"population": "P-5"}, "not connected"),
    ({"population": "P-1", "climate": "dry"}, "leans down"), ({"population": "P-1", "climate": "wetter"}, "up"),
])
def test_building_on_the_edge_only_leans_fires_up(choices, want):
    r = last(**choices)["wildfire"]
    assert r.label == want
    if choices.get("climate"):  # the number is the rain alone
        assert r.middle == last(climate=choices["climate"])["wildfire"].middle


@pytest.mark.parametrize(("climate", "middle"), [("dry", 61), ("wetter", 58)])
def test_large_fires_follow_heat(climate, middle):
    r = last(climate=climate)["large_fires"]
    assert r.middle == pytest.approx(middle, abs=0.5)
    assert (r.label, r.evidence) == ("up", "strong")
    assert last("P-1", "E-4", "W-5")["large_fires"].label == "not connected"


# Groundwater

@pytest.mark.parametrize(("choices", "city", "avra"), [
    (("P-1", "none", "none", "today", "144"), 2.2, 82),
    (("today", "E-5", "none", "today", "144"), 14.1, 177),
    (("today", "none", "none", "dry", "144"), -13.9, 154),
    (("today", "none", "none", "today", "22"), -13.2, -156),
    (("P-1", "E-4", "W-4", "dry", "72"), -20.1, -154),
    (("P-4", "E-2", "W-2", "wetter", "124"), 16.2, 100),
    (("P-1", "none", "none", "today", "72", "valley"), -11.9, -246),
    (("P-1", "none", "none", "today", "22", "valley"), -19.1, -379),
])
def test_groundwater_matches_whole_runs_of_the_states_model(choices, city, avra):
    """The feet are from running each whole combination in ADWR's model (rule_tests/groundwater_response.py)."""
    case = totals._run_case(Combination(*choices), totals._at(load_amounts(), "middle"))[-1]["case"]
    assert case.level == pytest.approx(city, abs=2.1)
    assert case.avra_level == pytest.approx(avra, rel=0.23)


def test_groundwater_from_unmeasured_soaking_has_no_number():
    town = combination({}, "144")
    r = effect(combination({"policy": "W-5"}, "144"), town)[0]["groundwater"]
    assert (r.label, r.middle) == ("leans up", None)
    assert "basin_soaking" in r.inputs and "basin_soaked_anyway" in r.inputs


def test_less_river_water_lowers_the_water_table():
    # Pima Mine Road loses 0.158 of 122,191 acre feet, at 5.4 feet for each 10,000 after 72 years: 10.4 feet.
    # Avra Valley pumps up to 47,000 more, at 1.2 feet for each 10,000: up to 5.6 feet
    r = last(river="22")["groundwater"]
    assert r.label == "down"
    assert -16 < r.middle < -10.4


# Greenness and desert birds over the town

def whole_area():
    """Greenness score x acres today."""
    outside = 500 * 141 + 2_900 - 32_461
    return 228_971 * 0.199 + outside * 0.215 + 10_000 * 0.45


@pytest.mark.parametrize(("choices", "score"), [
    ({"population": "P-1"}, 70_500 * 0.215 * -0.132),
    ({"population": "P-2"}, 26_000 * 0.215 * -0.25),
    ({"policy": "W-5"}, 3_400 * 0.75 * 0.447),
    ({"economy": "E-5"}, 10_000 * (0.21 - 0.45)),  # the farms only. No golf course was followed
])
def test_greenness_worked_out_by_hand(choices, score):
    r = last(**choices)["greenness"]
    assert r.middle == pytest.approx(100 * score / whole_area(), abs=0.01)
    assert r.low < r.high


def test_untested_land_gives_no_number_over_the_town():
    # 3,370 acres of golf from 0.46 to 0.21 is 1.4 percent more, which takes the farms' 4.1 past the limit of 5
    farms = last(economy="E-5")["greenness"]
    assert (farms.label, "Golf" in farms.reason) == ("leans down", True)
    for choices in ({"population": "P-5"}, {"policy": "W-2"}, {"policy": "W-4"}):
        found = last(**choices)
        assert {(found[n].label, found[n].middle) for n in ("greenness", "desert_birds")} == {("little change", None)}


def test_the_most_that_basins_keep_out_of_the_washes_uses_the_high_end():
    # P-3 has 380 acres of basins, at up to 4.16 acre feet each
    assert last("P-2")["river_water"].low - last("P-3")["river_water"].low == pytest.approx(380 * 4.16)
    assert "basin_soaking" in last("P-3")["river_water"].inputs


def test_rain_hardly_moves_desert_birds():
    r = last(climate="dry")["desert_birds"]
    assert r.label == "little change" and -5 < r.low < r.high < 5


def test_desert_birds_fall_with_paving():
    # 70,500 of 279,910 acres at 34.5 percent paved: 25.6 percent fewer species there. Less greenness gives back 0.24
    r = last("P-1")["desert_birds"]
    assert r.middle == pytest.approx(-6.2, abs=0.05)
    assert r.label == "down"


# Ranges

def test_every_uncertain_amount_reaches_the_ranges():
    """Moving one amount inside the ranges gives the same as running everything again with it moved."""
    amounts = load_amounts()
    rules = {"cap_used": lambda c: c.cap_used, "stored": lambda c: c.stored, "shortage": lambda c: c.shortage,
             "groundwater": lambda c: c.level, "river_water": results.river_water, "greenness": results._greenness,
             "desert_birds": results._desert_birds}
    lists = {"groundwater": results.UNCERTAIN_GROUND, "river_water": results.UNCERTAIN_RIVER,
             "greenness": results.UNCERTAIN_GREEN, "desert_birds": results.UNCERTAIN_BIRDS}
    for choices in (("none", "E-2", "W-5", "dry", "72"), ("P-1", "E-4", "W-4", "wetter", "22"),
                    ("P-4", "E-1", "W-1", "today", "124"), ("P-5", "E-5", "W-2", "dry", "144")):
        c = Combination(*choices)
        usual = totals._run_case(c, totals._at(amounts, "middle"))
        moved = totals._moved(c, amounts, [y["case"] for y in usual])
        for name, amount in amounts.items():
            if amount.low == amount.high:
                continue
            for end, value in enumerate((amount.low, amount.high)):
                fixed = {**amounts, name: replace(amount, value=value, low=value, high=value)}
                again = totals._run_case(c, totals._at(fixed, "middle"))
                for result, rule in rules.items():
                    for year in (20, -1):
                        want = rule(again[year]["case"])
                        if name in lists.get(result, results.UNCERTAIN_SUPPLY):
                            assert rule(moved[name][end][year]) == pytest.approx(want), (choices, name, result)
                        else:  # an amount left out of a result's list does not move it
                            assert rule(usual[year]["case"]) == pytest.approx(want), (choices, name, result)


# Damaged files and the database

@pytest.mark.parametrize(("file", "damage", "load", "error"), [
    (LARGE_FIRES_FILE, lambda d: d["path"]["dry"].update(middle=d["path"]["dry"]["middle"][:40]), load_large_fires,
     "zip|incomplete"),
    (LARGE_FIRES_FILE, lambda d: d["path"]["dry"].update(middle=[float("nan")] * 61), load_large_fires, "damaged"),
    (RESPONSE_FILE, lambda d: d["feet"].update(golf=d["feet"]["golf"][:40]), load_response, "groundwater answers"),
    (RESPONSE_FILE, lambda d: d["feet"].update(golf=[float("nan")] * 75), load_response, "groundwater answers"),
    (FIRE_RULE_FILE, lambda d: d.update(winter_mm=d["winter_mm"][:23]), load_fire_rule, "fire rule"),
    (FIRE_RULE_FILE, lambda d: d.update(draws=d["draws"][:5]), load_fire_rule, "fire rule"),
    (FIRE_RULE_FILE, lambda d: d.update(fit=[float("nan"), 1, 1]), load_fire_rule, "fire rule"),
])
def test_a_damaged_file_is_refused(tmp_path, file, damage, load, error):
    data = json.loads(file.read_text())
    damage(data)
    bad = tmp_path / file.name
    bad.write_text(json.dumps(data))
    with pytest.raises((AmountError, ValueError), match=error):
        load(bad)


def test_the_file_holds_what_the_entry_point_returns(tmp_path):
    c = Combination("P-1", "none", "W-5", "dry", "72")
    con = sqlite3.connect(build(tmp_path / "eod.sqlite", [c]))
    got = con.execute("SELECT year, result, label, evidence, low, middle, high, inputs, reason "
                      "FROM results JOIN notes USING (note)").fetchall()
    want = [(y.year, n, r.label, r.evidence, r.low, r.middle, r.high, r.inputs, r.reason)
            for y in run(c) for n, r in y.results.items()]
    assert sorted(got, key=str) == sorted(want, key=str)
    con.execute("PRAGMA foreign_keys = ON")
    for change in ("label = 'up' WHERE high < 0", "middle = NULL WHERE label = 'down'", "label = 'unclear'"):
        with pytest.raises(sqlite3.IntegrityError):
            con.execute(f"UPDATE results SET {change}")
    con.close()


def test_a_missing_result_stops_the_build(tmp_path):
    def broken(c, a):
        years = run(c, a)
        years[5].results.pop("desert_birds")
        return years
    with pytest.raises(BuildError, match="results"):
        build(tmp_path / "eod.sqlite", [TODAY], run=broken)
