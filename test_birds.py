"""Birds (ticket 17): the index's base, the riparian direction check and lever directions."""

import pytest

from engine import birds, groundwater
from engine.scenarios import CLIMATE_FUTURES

SETTINGS = [(f, dr) for f in CLIMATE_FUTURES for dr in (False, True)]


def _acct(codes, future, drought):
    run = groundwater.load()["representative_run"][future]
    return groundwater.inputs(codes, future, drought, run)["accounts"]


@pytest.mark.parametrize("group", birds.GROUPS)
def test_todays_inputs_give_100(group):
    assert birds.index(group, 0.0, 0.0, birds.load()["today_miles"]) == pytest.approx(100.0)


def test_riparian_falls_when_the_river_dries_and_rises_when_it_flows():
    today = birds.load()["today_miles"]
    dry = birds.index("riparian", 0.0, 0.0, {"heritage": 0.0, "northwest": 0.0})
    full = birds.index("riparian", 0.0, 0.0, {"heritage": 6.0, "northwest": 23.0})
    assert dry <= 100.0 <= full
    assert birds.index("riparian", 0.0, 0.0, today) == pytest.approx(100.0)


@pytest.mark.parametrize("dn", [-0.03, 0.0, 0.02])
def test_riparian_never_falls_with_greener_or_wetter(dn):
    miles = birds.load()["today_miles"]
    assert birds.index("riparian", dn + 0.005, 1.0, miles) >= birds.index("riparian", dn, 1.0, miles) - 1e-9
    more = {"heritage": miles["heritage"] + 2.0, "northwest": miles["northwest"]}
    assert birds.index("riparian", dn, 1.0, more) >= birds.index("riparian", dn, 1.0, miles) - 1e-9


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_w2_never_lowers_riparian_birds(future, drought):
    bau, w2 = _acct([], future, drought), _acct(["W-2"], future, drought)
    assert (w2["birds_riparian"][1:] >= bau["birds_riparian"][1:] - 1e-9).all()
