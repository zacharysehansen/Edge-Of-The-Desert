"""Wells at risk (ticket 13).

    pytest test_wells.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from engine import groundwater as G, wells
from pipeline import budget as B

YEARS = np.arange(2026, 2101)


@pytest.mark.parametrize("zone", B.ZONES)
def test_deeper_water_never_lowers_the_count(zone):
    ref = G.load()["dtw_ref_ft"][G.ZI[zone]]
    rng = np.random.default_rng(1)
    base = ref + np.cumsum(rng.normal(0, 3, len(YEARS)))
    for extra in (0.5, 5, 50, 500):
        a = np.array(wells.at_risk(zone, YEARS, base, ref)["at_risk"])
        b = np.array(wells.at_risk(zone, YEARS, base + extra, ref)["at_risk"])
        assert (b >= a).all()


@pytest.mark.parametrize("zone", B.ZONES)
def test_no_well_at_risk_at_the_reference_level(zone):
    ref = G.load()["dtw_ref_ft"][G.ZI[zone]]
    r = wells.at_risk(zone, YEARS, np.full(len(YEARS), ref), ref)
    assert max(r["at_risk"]) == 0 and min(r["counted"]) > 0


def test_wells_not_counted_before_they_are_drilled():
    w = wells.load()["wells"]["urban"]
    years = np.array([1950, 1990, 2026])
    r = wells.at_risk("urban", years, np.full(3, 5000.0), 0.0)     # every well past its depth
    for y, n, k in zip(years, r["counted"], r["at_risk"]):
        assert n == k == int((w["from_year"] <= y).sum())
    assert r["counted"][0] < r["counted"][1] < r["counted"][2]


def test_first_year_past():
    assert wells.first_year_past([2030, 2031, 2032], [0.05, 0.10, 0.11], 0.10) == 2032
    assert wells.first_year_past([2030], [0.05], 0.10) is None


def test_run_reports_wells_for_both_water_tables():
    r = G.run(["P-1"], "dry", False)["outputs"]
    for key in ("urban_groundwater", "recharge_groundwater"):
        w = r[key]["wells"]
        assert len(w["scenario_share"]) == len(w["bau_share"]) == 75
        assert all(0 <= s <= 1 for s in w["scenario_share"])
