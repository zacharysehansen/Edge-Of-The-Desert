import numpy as np
import pandas as pd

from pipeline import adwr_run as R, adwr_model_report as A


def _grid():
    ib = np.ones((2, 2, 2), int)
    top = np.full((2, 2), 100.0)
    botm = np.stack([np.full((2, 2), 50.0), np.full((2, 2), 0.0)])
    return ib, top, botm


def test_top_wet_skips_dry_upper_layer():
    ib, top, botm = _grid()
    h = np.stack([np.array([[80.0, 40.0], [80.0, 1e30]]), np.array([[79.0, 39.0], [79.0, 30.0]])])
    tw = R.top_wet(h, ib, botm)
    assert tw[0, 0] == 80 and tw[0, 1] == 39 and tw[1, 1] == 30


def test_storage_uses_sy_on_top_and_ss_below():
    ib, top, botm = _grid()
    h0 = np.stack([np.full((2, 2), 80.0), np.full((2, 2), 80.0)])
    h1 = h0 + 2.0
    sy = np.full((2, 2, 2), 0.1)
    ss = np.full((2, 2, 2), 1e-4)
    v = R.storage_ft(h0, h1, np.ones((2, 2), bool), ib, top, botm, sy, ss)
    assert np.isclose(v, 0.1 * 2 + 1e-4 * 50 * 2)


def test_held_terms_drops_mountain_front_underflow_and_outside_channel():
    t = {("urban", "recharge_mountain_front"): 1, ("", "recharge_channel"): 2,
         ("urban", "recharge_channel"): 3, ("recharge", "underflow_in"): 4, ("", "pumping"): 5}
    assert R.held_terms(t) == {("urban", "recharge_channel"): 3, ("", "pumping"): 5}


def test_totals_scale_only_the_lever():
    ti = pd.DataFrame({"year": 2011, "zone": ["urban", "urban", "river"],
                       "term": ["pumping", "recharge_facility", "pumping"], "af": [10.0, 20.0, 30.0]})
    t = R.totals_by_year(ti, [2011], {("urban", "pumping"): 1.1})[2011]
    assert np.isclose(t[("urban", "pumping")], 11) and t[("urban", "recharge_facility")] == 20
    assert t[("river", "pumping")] == 30


def test_zone_series_pairs_wells_and_needs_five():
    wc = pd.DataFrame({"zone": "urban", "year": [2011] * 5 + [2012] * 4,
                       "rise_ft": [1, 2, 3, 4, 5, 1, 1, 1, 1.0], "sim_ft": [0, 0, 9, 9, 9, 0, 0, 0, 0.0]})
    s = A.zone_series(wc)
    assert len(s) == 1 and s.observed_ft.iloc[0] == 3 and s.simulated_ft.iloc[0] == 9
