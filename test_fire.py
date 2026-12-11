"""Wildfire (ticket 15): the frozen cell model in the town and the build check in the results."""

import numpy as np
import pytest

from engine import demand, fire, groundwater
from engine.scenarios import CLIMATE_FUTURES

SETTINGS = [(f, dr) for f in CLIMATE_FUTURES for dr in (False, True)]


def _acct(codes, future, drought, key):
    run = groundwater.load()["representative_run"][future]
    return groundwater.inputs(codes, future, drought, run)["accounts"][key][1:]


def test_todays_inputs_give_todays_fires():
    d = fire.load()
    mean = np.mean([fire.expected_from(fire.inputs_for(y)) for y in range(2020, 2025)])
    assert mean == pytest.approx(d["fires0"])


def test_directions():
    d = fire.load()
    assert d["beta"]["log_wui"] > 0 and d["rain"]["fine"] > 0
    assert d["rates"]["grass"] > d["rates"]["shrub"]
    s0 = d["suburb0"]
    assert fire.expected(2050, 1.3 * s0) > fire.expected(2050, s0)       # more homes at the edge
    assert fire.expected(2050, s0, 1.5) > fire.expected(2050, s0, 1.0)   # wetter winter, more fuel


def test_buffelgrass_grows_then_holds_and_never_lowers_fires():
    assert fire.buffel_km2(2048) == pytest.approx(49.2, rel=1e-6)
    assert fire.buffel_km2(2100) == fire.buffel_km2(2048)
    s0 = fire.load()["suburb0"]
    years = range(2026, 2101)
    e = [fire.expected(y, s0) for y in years]
    assert (np.diff(e) >= -1e-12).all()


def test_core_residents_add_no_wildland_housing():
    a = demand.town(2050, {"population_core": 500000})
    b = demand.town(2050, {})
    assert a["suburb"] == pytest.approx(b["suburb"])


def test_classes():
    lo, hi = fire.load()["cuts"]
    assert fire.risk_class(lo - 1e-9) == 1 and fire.risk_class(lo) == 2 and fire.risk_class(hi) == 3


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_build_check(future, drought):
    bau = _acct([], future, drought, "fire_expected")
    # wildfire follows the weather: no scenario moves it, and years differ widely
    for code in ("P-1", "P-2", "P-5", "E-1", "E-5"):
        assert np.allclose(_acct([code], future, drought, "fire_expected"), bau)
    assert bau.max() > 1.5 * bau.min()


def test_run_reports_wildfire():
    r = groundwater.run(["P-1"], "middle", False)
    w = r["outputs"]["wildfire"]
    assert set(w["scenario"]) <= {1.0, 2.0, 3.0}
    assert len(w["expected"]) == len(r["years"])
    assert w["range"]["mildest"] < w["range"]["mean"] < w["range"]["worst"]
