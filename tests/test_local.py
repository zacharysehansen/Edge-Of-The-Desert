"""The local results: the same rules over only the place that a choice changes."""

import sqlite3

import pytest

from models.build import BuildError, build
from models.choices import Combination, load_amounts
from models.extra import EXTRA_RUNS
from models.totals import run

# P-5 without its green space is today's town
BARE = next(r for r in EXTRA_RUNS if r.name == "without new green space").change(load_amounts())


def local(population="P-5", economy="none", policy="none", climate="today"):
    year = run(Combination(population, economy, policy, climate), BARE)[-1]
    return {(q.place, q.name): q for q in year.local}


def middle(found, place, name):
    return found[place, name].result.middle


def test_todays_town_has_no_changed_places():
    assert local() == {}


def test_green_space():
    found = {(q.place, q.name): q for q in run(Combination("P-5", "none", "none", "today"))[-1].local}
    assert {place for place, _ in found} == {"green space"}
    assert middle(found, "green space", "greenness") == pytest.approx(64.1, abs=0.1)  # 0.131 to 0.215
    # 1 / 0.985 to the power 10 is 1.163, x 1.167 to the power 0.84
    assert middle(found, "green space", "wildlife") == pytest.approx(32.4, abs=0.2)
    assert all(q.result.status == "estimate" for q in found.values())


@pytest.mark.parametrize(("choices", "places"), [
    ({"population": "P-1"}, {"new homes"}),
    ({"population": "P-3"}, {"new homes", "rain basins"}),
    ({"economy": "E-1"}, {"new business land"}),
    ({"economy": "E-3"}, {"new business land", "rain basins"}),
    ({"economy": "E-4"}, {"retired farms and golf", "rain basins"}),
    ({"economy": "E-5"}, {"retired farms and golf"}),
    ({"policy": "W-1"}, set()),
    ({"policy": "W-2"}, {"downtown river"}),
    ({"policy": "W-5"}, {"rain basins"}),
    ({"climate": "dry"}, set()),
])
def test_only_places_a_choice_changes_are_listed(choices, places):
    assert {place for place, _ in local(**choices)} == places


def test_land_under_new_homes():
    # Birds: 0.918 to the power 3.45 is 0.7444. Greenness falls 0.132 x 0.215 = 0.0284, x -0.36 gives back 1.02 percent
    spread_out, compact = local("P-1"), local("P-2")
    green = spread_out["new homes", "greenness"].result
    assert (green.low, green.middle, green.high) == pytest.approx((-17.8, -13.2, -9.9), abs=0.05)
    assert middle(spread_out, "new homes", "desert_birds") == pytest.approx(-24.8, abs=0.1)
    # All natives: 0.985 to the power 3.45 is 0.949, x 1.167 to the power -0.284
    assert middle(spread_out, "new homes", "wildlife") == pytest.approx(-9.15, abs=0.05)
    assert middle(compact, "new homes", "greenness") == pytest.approx(-25.0, abs=0.05)
    assert middle(compact, "new homes", "desert_birds") == pytest.approx(-39.1, abs=0.1)
    assert green.status == "strong" and green.sure


def test_new_business_land():
    found = local(economy="E-2")
    green = found["new business land", "greenness"].result
    assert (green.low, green.middle, green.high) == pytest.approx((-100, -15, 63), abs=0.1)
    assert not green.sure
    # 0.918 to the power 8.52 is 0.4824, and greenness gives back 1.16 percent
    assert middle(found, "new business land", "desert_birds") == pytest.approx(-51.2, abs=0.1)


def test_retired_farms_and_golf():
    # 10,000 acres at 0.45 and 3,370 at 0.46 average 0.4525. Scrub is 0.21, industry 0.215 x 0.85 = 0.1828
    scrub, industry = local(economy="E-5"), local(economy="E-4")
    place = "retired farms and golf"
    assert middle(scrub, place, "greenness") == pytest.approx(-53.6, abs=0.1)
    assert middle(industry, place, "greenness") == pytest.approx(-59.6, abs=0.1)
    # 0.2425 less greenness x -0.36 is 8.7 percent more
    assert middle(scrub, place, "desert_birds") == pytest.approx(8.7, abs=0.1)
    # All natives: 1.167 to the power -2.425
    assert middle(scrub, place, "wildlife") == pytest.approx(-31.2, abs=0.1)
    # 0.4824 x (1 + 0.2697 x 0.36)
    assert middle(industry, place, "desert_birds") == pytest.approx(-47.1, abs=0.1)
    assert scrub[place, "greenness"].result.status == "estimate"


def test_downtown_river_and_basins():
    river = local(policy="W-2")
    assert middle(river, "downtown river", "river_water") == 2_850  # 3,150 less 300
    strip = river["downtown river", "greenness"].result
    assert strip.middle == pytest.approx(8.2, abs=0.1)  # 0.0175 over 0.214
    assert (strip.status, strip.sure) == ("estimate", False)
    birds = river["downtown river", "wildlife"].result
    assert (birds.low, birds.middle, birds.high) == pytest.approx((-6.1, 15.2, 31.8))
    assert birds.status == "likely"
    # 0.75 acres of plants x 0.447 over 0.199
    assert middle(local(policy="W-5"), "rain basins", "greenness") == pytest.approx(168.5, abs=0.5)


def test_rain_reaches_built_land():
    dry, today = local("P-1", climate="dry"), local("P-1")
    assert middle(dry, "new homes", "greenness") < middle(today, "new homes", "greenness") - 1
    assert dry["new homes", "desert_birds"].result.status == "estimate"  # rain on birds is not supported
    assert dry["new homes", "wildlife"].result.status == "likely"


def test_the_place_gives_the_citywide_loss_when_spread_over_the_whole_area():
    """New homes alone: local change x acres x the desert's greenness is the citywide change."""
    year = run(Combination("P-1", "none", "none", "today"))[-1]
    found = {(q.place, q.name): q for q in year.local}
    homes = found["new homes", "greenness"]
    whole = 58_867  # greenness score x acres today, as in test_results.py
    assert homes.result.middle * homes.acres * 0.215 / whole == pytest.approx(year.results["greenness"].middle, rel=0.001)


def test_the_file_holds_the_local_results(tmp_path):
    c = Combination("P-3", "none", "W-2", "dry")
    con = sqlite3.connect(build(tmp_path / "eod.sqlite", [c]))
    got = con.execute("SELECT year, place, result, acres, low, middle, high, direction, sure, status, reason "
                      "FROM local_results ORDER BY 1, 2, 3").fetchall()
    con.close()
    want = sorted((y.year, q.place, q.name, q.acres, q.result.low, q.result.middle, q.result.high, q.result.direction,
                   int(q.result.sure), q.result.status, q.result.reason) for y in run(c) for q in y.local)
    assert got == want
    assert len(got) == 75 * 7


def test_a_missing_local_year_stops_the_build(tmp_path):
    def broken(c, amounts):
        years = run(c, amounts)
        years[-1].local.pop()
        return years
    with pytest.raises(BuildError, match="local results"):
        build(tmp_path / "eod.sqlite", [Combination("P-1", "none", "none", "today")], run=broken)
