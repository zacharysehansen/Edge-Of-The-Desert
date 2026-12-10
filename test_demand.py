"""Demand (ticket 12): the build check fixed in the methodology, and the model's basic properties."""

import pytest

from engine import demand, groundwater
from engine.scenarios import CLIMATE_FUTURES

SETTINGS = [(f, dr) for f in CLIMATE_FUTURES for dr in (False, True)]


def _town_pumping(codes, future, drought):
    run = groundwater.load()["representative_run"][future]
    x = groundwater.inputs(codes, future, drought, run)
    return x["pumping"][1:].sum(), x["accounts"]


def test_base_year_reproduces_2020_to_2024():
    t = demand.town(2026, {"hold_population": 1})
    assert t["ratio"] == pytest.approx(1.0)
    assert t["gpcd"] == pytest.approx(demand.load()["gpcd0"])


def test_core_residents_use_less_than_suburban():
    d = demand.load()
    assert d["res_gpcd"]["core"] < d["res_gpcd"]["suburb"]
    core = demand.town(2050, {"population_core": 1e5})["ratio"]
    sub = demand.town(2050, {"population_suburb": 1e5})["ratio"]
    assert core < sub


def test_hotter_raises_and_dearer_lowers_use():
    assert demand.factor(2.0, 0.0, 0.0) > 1.0
    assert demand.factor(0.0, 0.0, 0.5) < 1.0


def test_indoor_floor_holds():
    d = demand.load()
    t = demand.town(2050, {"price_change": 1e6})
    assert t["gpcd"] == pytest.approx(d["business_gpcd"] + d["floor_gpcd"])


def test_holding_population_lowers_demand():
    assert demand.town(2060, {"hold_population": 1})["ratio"] < demand.town(2060, {})["ratio"]


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_more_people_raise_pumping(future, drought):
    bau, a0 = _town_pumping([], future, drought)
    more, a1 = _town_pumping(["P-1"], future, drought)
    assert a1["demand"][-1] > a0["demand"][-1]
    assert more > bau


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_higher_price_lowers_pumping(future, drought):
    bau, a0 = _town_pumping([], future, drought)
    dear, a1 = _town_pumping(["W-4"], future, drought)
    assert a1["demand"][-1] < a0["demand"][-1]
    assert dear < bau
