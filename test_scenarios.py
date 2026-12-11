"""Scenarios as data: definitions, combination rules and lever ramps.

    pytest test_scenarios.py -v

The v4 tests that ran scenarios through the monthly engine are in git
history on branch v4; their physical expectations (compact housing pumps
less than sprawl, retiring farms raises the water table, and so on) return
as budget-engine tests when that engine is built.
"""

from __future__ import annotations

import asyncio

import pytest

from engine import scenarios


def test_every_scenario_is_well_formed():
    for s in scenarios.load()["scenarios"]:
        assert {"code", "type", "vibe", "title", "description", "levers"} <= set(s)
        assert scenarios.FAMILIES[scenarios.family(s["code"])] == s["type"]
        assert set(s["levers"]) <= set(scenarios.LEVERS)


def test_codes_are_unique():
    codes = [s["code"] for s in scenarios.load()["scenarios"]]
    assert len(codes) == len(set(codes))


def test_one_per_family_is_allowed():
    scenarios.check_combination(["P-1", "E-5"])
    scenarios.check_combination([])


def test_two_from_one_family_are_rejected():
    with pytest.raises(ValueError):
        scenarios.check_combination(["P-1", "P-2"])


def test_unknown_code_is_rejected():
    with pytest.raises(ValueError):
        scenarios.check_combination(["Z-9"])


def test_ramp_is_linear_then_holds():
    ramp = scenarios.load()["ramp_years"]
    sched = scenarios.make_schedule(["P-1"])
    full = sched(ramp)["population_suburb"]
    assert full == pytest.approx(500000)
    assert sched(0)["population_suburb"] == 0
    assert sched(1)["population_suburb"] == pytest.approx(full / ramp)
    assert sched(ramp + 10)["population_suburb"] == pytest.approx(full)


def test_hold_population_is_a_switch_not_ramped():
    sched = scenarios.make_schedule(["P-5"])
    assert sched(0)["hold_population"] == 1
    assert sched(1)["hold_population"] == 1


def test_stacking_sums_levers():
    p, e = scenarios.full_strength(["P-3"]), scenarios.full_strength(["E-1"])
    both = scenarios.full_strength(["P-3", "E-1"])
    for lever in scenarios.LEVERS:
        assert both[lever] == pytest.approx(p[lever] + e[lever])


def test_endpoints():
    from aiohttp.test_utils import TestClient, TestServer

    from engine.server import create_app

    async def go():
        async with TestClient(TestServer(create_app())) as client:
            resp = await client.get("/api/scenarios")
            assert resp.status == 200
            body = await resp.json()
            assert len(body["scenarios"]) == len(scenarios.load()["scenarios"])
            assert body["climate_futures"] == list(scenarios.CLIMATE_FUTURES)

            bad = await client.post("/api/scenarios/run", json={"codes": ["P-1", "P-2"]})
            assert bad.status == 400
            ok = await client.post("/api/scenarios/run",
                                   json={"codes": ["P-1"], "climate_future": "dry", "megadrought": True})
            assert ok.status == 200
            out = (await ok.json())["outputs"]
            assert set(out) == {"urban_groundwater", "recharge_groundwater", "greenness", "river", "fish", "birds",
                                "wildfire", "mammals"}
            for bad_body in ({"codes": ["P-1"], "climate_future": "hot"},
                             {"codes": ["P-1"], "megadrought": "yes"}, {"codes": ["Z-9"]}):
                assert (await client.post("/api/scenarios/run", json=bad_body)).status == 400

    asyncio.run(go())
