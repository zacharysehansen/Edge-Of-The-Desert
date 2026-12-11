"""Desert mammals (ticket 18): the declared index and the build check in the methodology."""

import numpy as np
import pytest

from engine import groundwater, mammals
from engine.scenarios import CLIMATE_FUTURES

SETTINGS = [(f, dr) for f in CLIMATE_FUTURES for dr in (False, True)]
WATER = ["W-1", "W-2", "W-3", "W-4"]


def _acct(codes, future, drought):
    run = groundwater.load()["representative_run"][future]
    return groundwater.inputs(codes, future, drought, run)["accounts"]["mammals"][1:]


def test_today_is_100_and_matches_burnett():
    d = mammals.load()
    assert mammals.index_at(d["impervious0"]) == pytest.approx(100.0)
    assert mammals.species(0.0) == pytest.approx(6.78 + 0.004 * 484.77)
    assert mammals.index({}, 1.0) == pytest.approx(100.0)


def test_more_paving_never_raises_and_floor_holds():
    xs = np.linspace(-50000, 500000, 200)
    idx = [mammals.index({"impervious_acres": a}, 1.0) for a in xs]
    assert (np.diff(idx) <= 1e-12).all()
    assert min(idx) >= 0.0


def test_holding_population_removes_growth():
    assert mammals.index({"hold_population": 1}, 1.08) == pytest.approx(100.0)
    assert mammals.index({}, 1.08) < 100.0


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_build_check(future, drought):
    bau = _acct([], future, drought)
    for code in WATER:
        assert np.allclose(_acct([code], future, drought), bau), code
    sprawl, compact = _acct(["P-1"], future, drought), _acct(["P-2"], future, drought)
    assert (sprawl <= compact + 1e-12).all() and (compact <= bau + 1e-12).all()
    assert (_acct(["P-5"], future, drought) >= bau - 1e-12).all()


def test_run_reports_declared_mammals():
    r = groundwater.run(["P-1"], "middle", False)
    m = r["outputs"]["mammals"]
    assert len(m["scenario"]) == len(r["years"])
    assert all(rec["provenance"] == "declared" for rec in m["records"])
    assert m["final"]["verdict"] == "worse"
