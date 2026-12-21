"""Ensemble and headlines (ticket 19)."""

import numpy as np
import pytest

from engine import ensemble as E, groundwater as gw, wells


def test_216_combinations_at_most_one_per_family():
    combos = E.combinations()
    assert len(combos) == 216 and len(set(combos)) == 216 and combos[0] == ()


def test_wells_share_matches_engine_wells():
    d = gw.load()
    years = np.arange(2026, 2101)
    depth = np.linspace(d["dtw_ref_ft"][1] - 50, d["dtw_ref_ft"][1] + 200, len(years))
    want = wells.at_risk("urban", years, depth, d["dtw_ref_ft"][1])["share"]
    assert np.allclose(E.wells_share("urban", depth, d["dtw_ref_ft"][1]), want)


def test_bootstrap_sets_start_from_the_same_2020_to_2024_depth():
    m = E.members((), "middle", False)
    assert m["urban_groundwater"].shape == (5, 50, 75)
    # every parameter set and run starts 2026 within a few feet of the others
    assert np.ptp(m["urban_groundwater"][:, :, 0]) < 10


@pytest.mark.skipif(E.store() is None, reason="run python -m engine.ensemble first")
def test_store_passes_its_checks_and_serves_the_page():
    st = E.store()
    assert st["problems"] == []
    r = E.result(["W-3"], "dry", True)
    h = r["headlines"]["outputs"]["urban_groundwater"]
    assert h["futures"] == 30 and 0 <= h["futures_helped"] <= 30
    o = r["outputs"]["urban_groundwater"]
    assert all(lo - 1e-3 <= v <= hi + 1e-3 for v, lo, hi in zip(o["scenario"], o["band_low"], o["band_high"]))
    assert set(r["headlines"]["until"]) == set(E.THRESHOLDS)


def test_three_level_verdicts():
    v = gw._verdict
    assert v(0.0, "higher", 1.0) == "same" and v(0.005, "higher", 1.0) == "same"
    assert v(0.5, "higher", 1.0) == "better-small" and v(-0.5, "higher", 1.0) == "worse-small"
    assert v(-3.0, "lower", 1.0) == "better" and v(3.0, "lower", 1.0) == "worse"


def test_not_modeled_marks_missing_pathways_only():
    assert set(gw.not_modeled(["E-5"])) == {"wildfire", "mammals"}
    assert gw.not_modeled(["E-5"])["mammals"]["only"]
    assert not gw.not_modeled(["P-1", "E-5"])["mammals"]["only"]  # P-1's paving does reach mammals
    assert gw.not_modeled(["W-3"]) == {}
    r = E.result(["E-5"], "middle", False)
    assert r["outputs"]["wildfire"]["not_modeled"]["only"]
    assert r["headlines"]["outputs"]["wildfire"].get("not_modeled")


def test_large_fires_follow_heat_not_policy():
    from engine import fire
    a = E.result(["W-3"], "middle", False)["outputs"]["wildfire"]["large"]
    b = E.result([], "middle", True)["outputs"]["wildfire"]["large"]
    assert a == b  # neither the scenario nor the drought switch reaches large fires
    assert a["mean_2071_2100"] > a["mean_2026_2035"] > 0
    assert len(a["median"]) == len(a["years"]) == 75
    assert fire.load_large()["heat_slope"][0] > 2 * fire.load_large()["heat_slope"][1]
