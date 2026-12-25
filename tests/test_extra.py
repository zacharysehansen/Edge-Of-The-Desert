"""The runs outside the 864 (ticket 13)."""

import sqlite3

import pytest

from models.build import build
from models.choices import Combination, load_amounts
from models.extra import EXTRA_RUNS
from models.totals import run

RUNS = {r.name: r for r in EXTRA_RUNS}


def both(name, *choices):
    """2100 without and with the change."""
    c, amounts = Combination(*choices), load_amounts()
    assert RUNS[name].applies(c)
    return run(c, amounts)[-1], run(c, RUNS[name].change(amounts))[-1]


def test_the_runs_are_the_ones_in_the_design():
    assert set(RUNS) == {"lower use", "compact homes at 58 gallons", "air cooled data centers", "P-4 without basins",
                         "E-3 and E-4 without basins", "worst river case", "without new green space"}


def test_use_falls_by_a_sixth_by_2100_and_today_stays_the_same():
    c, amounts = Combination("P-5", "none", "none", "today"), load_amounts()
    usual, lower = run(c, amounts), run(c, RUNS["lower use"].change(amounts))
    assert lower[-1].water["needed"].middle == pytest.approx(usual[-1].water["needed"].middle * 5 / 6)
    assert lower[0].water["needed"].middle == pytest.approx(usual[0].water["needed"].middle, rel=0.003)
    # 762,000 people x 74 gallons / 6 = 10,527 acre feet less, x 0.61 x 0.62
    assert lower[-1].results["river_water"].middle == pytest.approx(-3_981, rel=0.005)


def test_compact_homes_use_less():
    usual, lower = both("compact homes at 58 gallons", "P-2", "none", "none", "today")
    # 500,000 people x 15 gallons
    assert usual.water["needed"].middle - lower.water["needed"].middle == pytest.approx(8_401, rel=0.001)


def test_air_cooled_data_centers_leave_water_in_the_river():
    _, dry = both("air cooled data centers", "P-5", "E-1", "none", "today")
    assert dry.results["river_water"].middle == pytest.approx(-100)


@pytest.mark.parametrize(("name", "choices"), [
    ("P-4 without basins", ("P-4", "none")), ("E-3 and E-4 without basins", ("P-5", "E-3")),
    ("E-3 and E-4 without basins", ("P-5", "E-4"))])
def test_no_basins_changes_greenness_and_the_birds_and_groundwater_that_follow(name, choices):
    usual, bare = both(name, *choices, "none", "today")
    assert bare.basin_acres == 0 < usual.basin_acres
    assert bare.results["greenness"].middle < usual.results["greenness"].middle
    assert bare.results["groundwater"].middle < usual.results["groundwater"].middle
    # Desert birds follow greenness, and only that: -3.6 percent of species for each 0.1
    greener = usual.results["greenness"].middle - bare.results["greenness"].middle
    birds = usual.results["desert_birds"].middle - bare.results["desert_birds"].middle
    assert birds == pytest.approx(greener * 0.199 / 0.1 * -0.036, rel=0.1)
    assert bare.water == usual.water


def test_the_worst_river_case():
    _, worst = both("worst river case", "none", "none", "none", "dry")
    assert worst.water["river"].middle == 22_000


def test_extra_runs_sit_in_their_own_tables(tmp_path):
    c = [Combination("P-5", "none", "none", "today"), Combination("P-2", "none", "none", "dry")]
    con = sqlite3.connect(build(tmp_path / "eod.sqlite", c))
    got = set(con.execute("SELECT DISTINCT run, combination FROM extra_results"))
    want = {(r.name, i.id) for r in EXTRA_RUNS for i in c if r.applies(i)}
    assert got == want == set(con.execute("SELECT DISTINCT run, combination FROM extra_water"))
    assert con.execute("SELECT count(*) FROM extra_results").fetchone()[0] == len(want) * 75 * 8
    assert con.execute("SELECT count(*) FROM results").fetchone()[0] == 2 * 75 * 8
    con.close()


def test_leaving_out_business_basins_keeps_the_basins_of_new_homes():
    _, bare = both("E-3 and E-4 without basins", "P-3", "E-3", "none", "today")
    assert bare.basin_acres == pytest.approx(380)


def test_business_basins_arrive_with_the_business():
    years = {y.year: y for y in run(Combination("P-5", "E-3", "none", "today"))}
    assert years[2050].basin_acres == pytest.approx(2_780 * 0.0146)
