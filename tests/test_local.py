"""The local results: the same rules over only the place that a choice changes."""

import sqlite3

import pytest

from models.build import BuildError, build
from models.choices import Combination
from models.totals import run


def local(population="today", economy="none", policy="none", climate="today"):
    year = run(Combination(population, economy, policy, climate))[-1]
    return {(q.place, q.name): q for q in year.local}


def middle(found, place, name):
    return found[place, name].result.middle


def test_todays_town_has_no_changed_places():
    assert local() == {}


def test_green_space_has_a_direction_and_no_number():
    found = local("P-5")
    assert set(found) == {("green space", "greenness"), ("green space", "desert_birds")}
    assert all((q.result.label, q.result.middle) == ("leans up", None) for q in found.values())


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
    assert middle(compact, "new homes", "greenness") == pytest.approx(-25.0, abs=0.05)
    assert middle(compact, "new homes", "desert_birds") == pytest.approx(-39.1, abs=0.1)
    assert (green.label, green.evidence) == ("down", "strong")


def test_new_business_land():
    found = local(economy="E-2")
    green = found["new business land", "greenness"].result
    assert (green.low, green.middle, green.high) == pytest.approx((-100, -15, 63), abs=0.1)
    assert green.label == "leans down"
    # 0.918 to the power 8.52 is 0.4824, and greenness gives back 1.16 percent
    assert middle(found, "new business land", "desert_birds") == pytest.approx(-51.2, abs=0.1)


def test_retired_farms_and_golf():
    # The number is for the farms, at 0.45. Scrub is 0.21, industry 0.215 x 0.85 = 0.1828
    scrub, industry = local(economy="E-5"), local(economy="E-4")
    place = "retired farms and golf"
    green = scrub[place, "greenness"].result
    assert green.middle == pytest.approx(-53.3, abs=0.1)
    # farms that closed near Tucson and Phoenix were at 0.242: 0.21 over 0.242 is 13 percent less
    assert (green.label, green.high) == ("down", pytest.approx(-13.2, abs=0.1))
    assert middle(industry, place, "greenness") == pytest.approx(-59.4, abs=0.1)
    # No closed farm's birds were followed
    assert (scrub[place, "desert_birds"].result.label, middle(scrub, place, "desert_birds")) == ("leans up", None)
    assert (industry[place, "desert_birds"].result.label, middle(industry, place, "desert_birds")) == ("leans down", None)


def test_downtown_river_and_basins():
    river = local(policy="W-2")
    assert middle(river, "downtown river", "river_water") == 2_850  # 3,150 less 300
    strip = river["downtown river", "greenness"].result
    assert (strip.label, strip.middle) == ("leans up", None)
    birds = river["downtown river", "river_birds"].result
    assert (birds.low, birds.middle, birds.high) == pytest.approx((-6.1, 15.2, 31.8))
    assert (birds.label, birds.evidence) == ("leans up", "likely")
    # 0.75 acres of plants x 0.447 over 0.199
    basins = local(policy="W-5")["rain basins", "greenness"].result
    assert (basins.label, basins.middle) == ("up", pytest.approx(168.5, abs=0.5))


def test_rain_reaches_built_land():
    dry, today = local("P-1", climate="dry"), local("P-1")
    assert middle(dry, "new homes", "greenness") < middle(today, "new homes", "greenness") - 1


def test_the_place_gives_the_townwide_loss_when_spread_over_the_whole_area():
    """New homes alone: local change x acres x the desert's greenness is the change over the town."""
    year = run(Combination("P-1", "none", "none", "today"))[-1]
    homes = next(q for q in year.local if (q.place, q.name) == ("new homes", "greenness"))
    whole = 228_971 * 0.199 + 40_939 * 0.215 + 10_000 * 0.45  # greenness score x acres today
    assert homes.result.middle * homes.acres * 0.215 / whole == pytest.approx(year.results["greenness"].middle, rel=0.001)


def test_the_file_holds_the_local_results(tmp_path):
    c = Combination("P-3", "none", "W-2", "dry")
    con = sqlite3.connect(build(tmp_path / "eod.sqlite", [c]))
    got = con.execute("SELECT year, place, result, acres, label, evidence, low, middle, high, inputs, reason "
                      "FROM local_results JOIN notes USING (note) ORDER BY 1, 2, 3").fetchall()
    con.close()
    want = sorted((y.year, q.place, q.name, q.acres, q.result.label, q.result.evidence, q.result.low, q.result.middle,
                   q.result.high, q.result.inputs, q.result.reason) for y in run(c) for q in y.local)
    assert got == want
    assert len(got) == 75 * 7  # homes and basins each have greenness and birds, and the river has three


def test_a_missing_local_year_stops_the_build(tmp_path):
    def broken(c, amounts):
        years = run(c, amounts)
        years[-1].local.pop()
        return years
    with pytest.raises(BuildError, match="local results"):
        build(tmp_path / "eod.sqlite", [Combination("P-1", "none", "none", "today")], run=broken)
