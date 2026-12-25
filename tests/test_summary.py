"""The summary: the difference between two towns. Expected values are worked out by hand."""

import pytest

from models.build import every_combination
from models.summary import CHOICES, FIRE_COLUMNS, LAND_COLUMNS, WATER_COLUMNS, combination, effect, write

GROWING = combination({"population": "none"}, "144")


def policy(code, river="144"):
    return effect(combination(CHOICES[code], river), combination({"population": "none"}, river))[0]


def test_the_same_town_twice_has_no_effect():
    town, places = effect(GROWING, GROWING)
    assert {r.label for r in town.values()} == {"not connected"} and places == []


def test_a_price_rise_cuts_the_water_of_everyone_in_a_growing_town():
    # 0.07 of 762,000 x 74 and 185,000 x 73 gallons a day, of which 0.61 x 0.63 reaches the river
    saved = 0.07 * (762_000 * 74 + 185_000 * 73) * 365 / 325_851
    town = policy("W-4")
    assert town["river_water"].middle == pytest.approx(-saved * 0.61 * 0.63, rel=1e-6)
    assert (town["river_water"].label, town["wildfire"].label) == ("down", "not connected")


def test_amounts_that_move_both_towns_alike_cancel():
    # Storage fills to the assumed limit in both, so the limit itself is not in the range of a small choice
    r = effect(combination(CHOICES["E-3"], "144"), combination({}, "144"))[0]["stored"]
    assert r.middle == 0 and -100_000 < r.low <= r.high == 0


def test_growth_at_an_empty_reservoir_is_little_change_and_not_unconnected():
    town = effect(combination(CHOICES["P-1"], "72"), combination({}, "72"))[0]
    assert (town["stored"].label, town["shortage"].label) == ("little change", "up")


def test_every_choice_and_every_kind_of_input_is_in_the_file(tmp_path):
    text = write(tmp_path / "summary.md").read_text()
    used = {v for chosen in CHOICES.values() for v in chosen.values()}
    assert used == {v for c in every_combination() for v in (c.population, c.economy, c.policy, c.climate)} - {"today"}
    for title in (*WATER_COLUMNS.values(), *FIRE_COLUMNS.values(), *LAND_COLUMNS.values(), "basin soaking", "golf acres"):
        assert title in text
    for line in text.splitlines():
        if line.startswith("|"):
            assert all(part.strip() for part in line.strip("|").split("|")), line
