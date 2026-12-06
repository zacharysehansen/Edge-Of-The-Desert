"""Scenario tokens — .scratch/scenario-demo ticket 01.

    pytest test_scenarios.py -v
"""

from __future__ import annotations

import asyncio

import pytest

from engine import scenarios
from engine.models import MODEL_IDS
from engine.stock_flow import StockFlowEngine


def test_empty_schedule_changes_nothing():
    eng = StockFlowEngine(tier="local")
    plain = eng.simulate(horizon_years=30)
    hooked = eng.simulate(horizon_years=30, schedule=lambda year_index: {})
    for a, b in zip(plain, hooked):
        for key in MODEL_IDS:
            assert a[key]["value"] == b[key]["value"]


def test_no_scenario_matches_bau():
    result = scenarios.run([])
    for out in result["outputs"].values():
        assert out["scenario"] == out["bau"]


def test_ramp_is_linear_then_holds():
    ramp = scenarios.load()["ramp_years"]
    sched = scenarios.make_schedule(["P-1"])
    full = sched(ramp)["_token_population"]
    assert full == pytest.approx(500000)
    assert sched(1)["_token_population"] == pytest.approx(full / ramp)
    assert sched(ramp // 2)["_token_population"] == pytest.approx(full * (ramp // 2) / ramp)
    assert sched(ramp + 10)["_token_population"] == pytest.approx(full)
    assert sched(0)["_token_population"] == 0


def test_impervious_acres_convert_to_points_of_cover():
    sched = scenarios.make_schedule(["P-1"])
    region_acres = scenarios.engine().structural.c["region_acres"]
    assert sched(100)["_token_impervious_pp"] == pytest.approx(23333 / region_acres * 100)


def test_p1_moves_the_aquifer_the_physical_way():
    result = scenarios.run(["P-1"])
    gw = result["outputs"]["groundwater"]
    assert gw["final"]["diff"] > 0  # more people, more pumping, deeper water
    assert len(result["years"]) == scenarios.load()["horizon_years"]
    assert result["years"][-1] == 2075


def test_unknown_code_is_rejected():
    with pytest.raises(ValueError):
        scenarios.run(["Z-9"])


def test_unknown_climate_is_rejected():
    with pytest.raises(ValueError):
        scenarios.run(["P-1"], climate_future="tropical")


def test_endpoints():
    asyncio.run(_check_endpoints())


async def _check_endpoints():
    from aiohttp.test_utils import TestClient, TestServer

    from engine.server import create_app

    async with TestClient(TestServer(create_app())) as client:
        await _exercise(client)


async def _exercise(client):
    resp = await client.get("/api/scenarios")
    assert resp.status == 200
    codes = [s["code"] for s in (await resp.json())["scenarios"]]
    assert "P-1" in codes

    resp = await client.post("/api/scenarios/run", json={"codes": ["P-1"]})
    assert resp.status == 200
    body = await resp.json()
    assert set(body["outputs"]) == set(MODEL_IDS)
    assert body["outputs"]["groundwater"]["final"]["diff"] > 0

    resp = await client.post("/api/scenarios/run", json={"codes": ["Z-9"]})
    assert resp.status == 400


# ── tickets 05 and 06: climate futures and the ensemble band ───────────────

def test_baseline_is_steady_climate_and_climate_shows_in_the_difference():
    steady = scenarios.run(["P-1"], climate_future="hold")
    hot = scenarios.run(["P-1"], climate_future="hot_dry")
    for k in MODEL_IDS:
        # The baseline does not move with the chosen climate.
        assert steady["outputs"][k]["bau"] == hot["outputs"][k]["bau"]
    # Wildfire carries no human lever: under steady climate it matches the
    # baseline exactly, and under hot and dry the whole difference is climate.
    assert steady["outputs"]["wildfire"]["final"]["diff"] == 0
    hot_out = hot["outputs"]
    assert hot_out["wildfire"]["final"]["verdict"] == "worse"
    assert hot_out["ndvi"]["final"]["diff"] < steady["outputs"]["ndvi"]["final"]["diff"]
    assert hot_out["surface_water"]["final"]["diff"] < steady["outputs"]["surface_water"]["final"]["diff"]


def test_climate_alone_shows_with_no_scenario():
    hot = scenarios.run([], climate_future="hot_dry")["outputs"]
    assert hot["wildfire"]["final"]["diff"] > 0
    assert hot["ndvi"]["final"]["diff"] < 0


def test_ensemble_band_brackets_years():
    result = scenarios.run(["P-1"], ensemble_n=20)
    for out in result["outputs"].values():
        assert len(out["band_low"]) == len(out["band_high"]) == len(result["years"])
        assert all(lo <= hi for lo, hi in zip(out["band_low"], out["band_high"]))


def test_ensemble_run_is_fast_enough_for_a_click():
    import time
    t = time.perf_counter()
    scenarios.run(["P-1"], climate_future="hot_dry", ensemble_n=20)
    assert time.perf_counter() - t < 2.0


# ── tickets 02 and 04: all ten rows, and stacking a P with an E ────────────

ALL_CODES = [f"P-{i}" for i in range(1, 6)] + [f"E-{i}" for i in range(1, 6)]


def test_all_ten_rows_are_defined_and_run():
    codes = [s["code"] for s in scenarios.scenario_list()]
    assert codes == ALL_CODES
    for s in scenarios.load()["scenarios"]:
        assert set(s["levers"]) <= set(scenarios.LEVERS)
        assert set(s["basis"]) >= set(s["levers"]) - {"population"}
        result = scenarios.run([s["code"]])
        assert set(result["outputs"]) == set(MODEL_IDS)


def test_p5_holds_population_at_todays_level():
    eng = scenarios.engine()
    traj = eng.simulate(horizon_years=50, schedule=scenarios.make_schedule(["P-5"]))
    sched = scenarios.make_schedule(["P-5"])
    for i, year in enumerate(traj, start=1):
        assert year["_stocks"]["population_delta"] + sched(i)["_token_population"] == pytest.approx(0, abs=1e-6)


def test_stacking_sums_the_two_schedules():
    both = scenarios.make_schedule(["P-2", "E-1"])
    p, e = scenarios.make_schedule(["P-2"]), scenarios.make_schedule(["E-1"])
    for year_index in (1, 12, 25, 40):
        for key, value in both(year_index).items():
            assert value == pytest.approx(p(year_index)[key] + e(year_index)[key])


def test_two_rows_of_one_type_are_rejected():
    with pytest.raises(ValueError):
        scenarios.run(["P-1", "P-2"])


def test_retiring_irrigation_raises_the_water_table():
    gw = scenarios.run(["E-5"])["outputs"]["groundwater"]["final"]
    assert gw["diff"] < 0  # shallower than business as usual


# ── decisions L1, L2, L5 (2026-11-24) ──────────────────────────────────────

def _gw(code):
    return scenarios.run([code])["outputs"]["groundwater"]["final"]["diff"]


def test_compact_housing_pumps_less_than_sprawl():
    assert _gw("P-2") < _gw("P-1")


def test_gsi_pumps_less_than_compact_alone():
    assert _gw("P-3") < _gw("P-2")


def test_wastewater_only_river_gain_is_neutral():
    river = scenarios.run(["P-2"])["outputs"]["surface_water"]
    assert river["final"]["diff"] > 0
    assert river["final"]["verdict"] == "same"
    assert river["final"]["wastewater_gain"] is True


def test_effluent_constant_is_restored_after_a_run():
    before = scenarios.engine().structural.c["effluent_return_fraction"]
    scenarios.run(["P-1"])
    assert scenarios.engine().structural.c["effluent_return_fraction"] == before


def test_groundwater_deeper_is_always_worse():
    gw = scenarios.run(["P-1"])["outputs"]["groundwater"]
    assert set(gw["verdicts"][5:]) == {"worse"}


# ── card notes for results that are not what you would first expect ────────

def test_river_note_names_wastewater_and_pavement_for_sprawl():
    note = scenarios.run(["P-1"])["outputs"]["surface_water"]["note"]
    assert "wastewater" in note and "pavement" in note


def test_river_note_names_the_drier_climate():
    note = scenarios.run([], climate_future="hot_dry")["outputs"]["surface_water"]["note"]
    assert "drier climate" in note


def test_retiring_farms_explains_lower_greenness():
    note = scenarios.run(["E-5"])["outputs"]["ndvi"]["note"]
    assert note and "greener than desert" in note


def test_counterfactual_constants_are_restored():
    c = scenarios.engine().structural.c
    before = (c["effluent_return_fraction"], c["runoff_coefficient_impervious"])
    scenarios.run(["P-1"])
    assert (c["effluent_return_fraction"], c["runoff_coefficient_impervious"]) == before
