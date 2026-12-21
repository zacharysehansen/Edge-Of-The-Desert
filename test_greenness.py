"""Greenness (ticket 14): exported trees, monotone directions and the lever directions in the methodology."""

import numpy as np
import pytest

from engine import demand, gbm, greenness, groundwater
from engine.scenarios import CLIMATE_FUTURES

SETTINGS = [(f, dr) for f in CLIMATE_FUTURES for dr in (False, True)]


def _ndvi(codes, future, drought):
    run = groundwater.load()["representative_run"][future]
    return groundwater.inputs(codes, future, drought, run)["accounts"]["ndvi"][1:]


def test_base_inputs_give_todays_ndvi():
    d = greenness.load()
    assert greenness.ndvi(d["base_inputs"]) == pytest.approx(d["ndvi0"])
    assert greenness.index(d["ndvi0"]) == pytest.approx(100.0)


@pytest.mark.parametrize("name,sign", [("gpcd", 1), ("impervious", -1), ("canopy", 1),
                                       ("rain_summer_in", 1), ("rain_winter_in", 1)])
def test_constrained_inputs_move_greenness_one_way(name, sign):
    d = greenness.load()
    b = d["base_inputs"]
    vals = np.linspace(0.2 * b[name], 3.0 * b[name] + 1.0, 40)
    out = [gbm.predict(d["model"], b | {name: v}) for v in vals]
    assert (sign * np.diff(out) >= -1e-12).all()


def test_harvested_rain_counts_as_water_for_greenness():
    t = demand.town(2050, {"gsi_existing_share": 0.1})
    t0 = demand.town(2050, {})
    assert t["gpcd"] < t0["gpcd"]
    assert t["green_gpcd"] == pytest.approx(t0["green_gpcd"])


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_levers_never_move_greenness_the_wrong_way(future, drought):
    bau = _ndvi([], future, drought)
    assert (_ndvi(["W-4"], future, drought) <= bau + 1e-12).all()   # dearer water, less watering
    assert (_ndvi(["W-5"], future, drought) >= bau - 1e-12).all()   # harvested rain still waters
    assert (_ndvi(["E-1"], future, drought) <= bau + 1e-12).all()   # more paving


def test_retired_golf_lowers_greenness_while_golf_is_greener():
    g = greenness.golf()
    assert g["golf_ndvi"] > g["desert_ndvi"] and g["golf_ndvi"] > g["built_ndvi"]
    assert greenness.golf_change({"golf_desert_share": 0.5}) < 0
    assert greenness.golf_change({"golf_built_share": 0.5}) < greenness.golf_change({"golf_desert_share": 0.5})
    # the two scenarios together retire at most the whole golf area
    both = greenness.golf_change({"golf_desert_share": 0.8, "golf_built_share": 0.8})
    assert both >= greenness.golf_change({"golf_built_share": 1.0}) - 1e-12


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_golf_scenarios_lower_greenness(future, drought):
    bau = _ndvi([], future, drought)
    assert (_ndvi(["E-5"], future, drought) <= bau + 1e-12).all()
    assert (_ndvi(["E-4"], future, drought) <= bau + 1e-12).all()
    assert _ndvi(["E-5"], future, drought)[-1] < bau[-1]


def test_business_as_usual_growth_is_built_on_land_and_held_population_removes_it():
    from engine import greenness as G
    mix, p0 = {"suburb": 0.8, "core": 0.2}, 1_000_000
    lv = G.with_growth_land({"built_medium_acres": 100.0}, 1.075, mix, p0)
    assert abs(lv["built_sprawl_acres"] - 75_000 * 0.8 / 7.5) < 1e-6
    assert abs(lv["built_medium_acres"] - (100.0 + 75_000 * 0.2 / 37.5)) < 1e-6
    held = G.with_growth_land({"hold_population": 1.0}, 1.075, mix, p0)
    assert "built_sprawl_acres" not in held
    assert G.with_growth_land({}, 0.95, mix, p0)["built_sprawl_acres"] == 0.0
