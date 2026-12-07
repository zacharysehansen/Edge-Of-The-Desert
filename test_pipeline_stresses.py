"""Ticket 02: reading the ADWR Tucson model and splitting recharge by cell."""

import numpy as np

from pipeline import adwr_model as am


def _rch(years=50):
    r = np.zeros((years, 2, 3))
    r[:, 0, 0] = 100.0                      # constant: mountain front
    r[:, 0, 0][::4] = 100.0 * 366 / 365     # leap years keep it constant
    r[:, 0, 1] = 10.0
    r[am.FLOOD_YEAR - am.FIRST_YEAR, 0, 1] = 80.0   # flood spike: channel
    r[:, 1, 0] = np.linspace(0, 50, years)  # rising, no flood: incidental
    return r


def test_classify_recharge_by_cell_behaviour():
    cls = am.classify_recharge(_rch())
    assert cls[0, 0] == "mountain_front" and cls[0, 1] == "channel"
    assert cls[1, 0] == "incidental" and cls[0, 2] == ""


def test_effluent_reach_is_river_channel_north_of_roger_road():
    cls = np.array([["channel", "channel", "incidental"]], dtype=object)
    zone = np.array([["river", "river", "river"]], dtype=object)
    lat = np.array([[32.35, 32.10, 32.35]])
    out = am.mark_effluent_reach(cls, zone, lat)
    assert list(out[0]) == ["effluent_reach", "channel", "incidental"]


def test_read_wells_takes_year_from_period_number(tmp_path):
    p = tmp_path / "x.wel"
    p.write_text(
        "# header\n      6000       39 NOPRINT\n"
        "         2                                   Stress Period 1 - 1940\n"
        "         3         1        63     4356.0  UF Falcon Valley\n"
        "         1         5         5    -4356.0  MU CITY WELL\n"
        "         1                                   Stress Period 2  1941\n"
        "         1         5         5    -8712.0  MR RECOVERY\n")
    w = am.read_wells(p)
    assert list(w.year) == [1940, 1940, 1941]
    assert list(w.row) == [0, 4, 4] and list(w.col) == [62, 4, 4]
    assert abs(w.af.iloc[0] - 4356 * 366 / 43560) < 1e-9
    assert w.tag.tolist() == ["UF", "MU", "MR"]


def test_appendix_d_treats_garbled_numbers_as_missing(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text(
        "   38    1977      261,787     10,27-         18,779      290,835      24,518    349,593"
        "     3,349       377,460       -86,624    -5,034,014\n")
    d = am.appendix_d(p)
    assert d.recharge.iloc[0] == 261787 and np.isnan(d.pumpage_in.iloc[0])
    assert d.storage_change.iloc[0] == -86624


def test_listing_budget_differences_cumulative_volumes(tmp_path):
    def block(sp, rch, wells_out):
        return (f"  VOLUMETRIC BUDGET FOR ENTIRE MODEL AT END OF TIME STEP   12, STRESS PERIOD {sp:3d}\n"
                "           IN:                                      IN:\n"
                f"            RECHARGE = {rch:.4f}              RECHARGE =    1.0000\n"
                "          OUT:                                     OUT:\n"
                f"               WELLS = {wells_out:.4f}                 WELLS =    1.0000\n"
                " PERCENT DISCREPANCY =           0.00\n")
    p = tmp_path / "x.lst"
    p.write_text(block(1, 43560 * 10, 43560 * 5) + block(2, 43560 * 25, 43560 * 12))
    b = am.listing_budget(p)
    assert list(b.year) == [1940, 1941]
    assert list(b.in_recharge) == [10, 15] and list(b.out_wells) == [5, 7]
