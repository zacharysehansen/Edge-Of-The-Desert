"""The first full run (ticket 11): every combination and climate setting runs,
and the two water policies move the zones they should.

    pytest test_full_run.py -v
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from engine import groundwater as G, scenarios
from engine.contract import OUTPUT_META

SETTINGS = [(f, d) for f in scenarios.CLIMATE_FUTURES for d in (False, True)]


def combinations():
    by = {}
    for s in scenarios.load()["scenarios"]:
        by.setdefault(scenarios.family(s["code"]), [None]).append(s["code"])
    for combo in itertools.product(*by.values()):
        yield [c for c in combo if c]


def test_every_combination_and_setting_returns_both_outputs():
    n = 0
    for codes in combinations():
        for f, d in SETTINGS:
            x = G.levels(codes, f, d, G.load()["representative_run"][f])
            assert x["depth"].shape == (75, 3) and np.isfinite(x["depth"]).all()
            n += 1
    assert n == len(list(combinations())) * 6


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_w1_raises_the_recharge_zone(future, drought):
    r = G.run(["W-1"], future, drought)["outputs"]["recharge_groundwater"]["final"]
    assert r["scenario"] < r["bau"]          # depth below land surface: smaller is higher


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_w3_leaves_the_urban_zone_no_lower(future, drought):
    r = G.run(["W-3"], future, drought)["outputs"]["urban_groundwater"]["final"]
    assert r["scenario"] <= r["bau"] + 1e-6


def test_no_scenario_is_business_as_usual():
    r = G.run([], "middle", False)["outputs"]
    for o in r.values():
        assert o["scenario"] == o["bau"] and set(o["verdicts"]) == {"same"}


def test_records_follow_the_contract_and_band_holds_the_line():
    r = G.run(["P-1"], "wet", False)
    for key, o in r["outputs"].items():
        assert o["unit"] == OUTPUT_META[key]["unit"] and len(o["records"]) == len(r["years"])
        for rec, lo, hi in zip(o["records"], o["band_low"], o["band_high"]):
            assert rec["band_low"] <= rec["value"] + 1e-9 and rec["value"] <= rec["band_high"] + 1e-9
            assert rec["provenance"] == OUTPUT_META[key]["provenance"] and lo <= hi


def test_ledger_and_accounts_never_go_negative():
    for codes in (["W-1"], ["W-3"], ["P-1"]):
        for f, d in SETTINGS:
            a = G.run(codes, f, d)["accounts"]
            for k, v in a.items():
                assert min(v) >= -1e-6, (codes, f, d, k)


def test_osc_ticks_carry_both_outputs():
    t = G.ticks(G.run(["W-1"], "dry", False))
    assert len(t) == 75 and t[0]["year"] == 2026
    assert {"urban_groundwater", "recharge_groundwater"} <= set(t[0])
