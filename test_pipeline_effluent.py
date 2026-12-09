"""Tests for ADWR's effluent workbook parser and the revision 4 double count."""

import numpy as np
import pandas as pd

from pipeline import budget_inputs as bi, effluent as ef


def test_number_repairs_text():
    assert ef._number("25. 4") == (25.4, True)
    assert ef._number("24..68") == (24.68, True)
    assert ef._number("23.4/") == (23.4, True)
    assert ef._number(22.5) == (22.5, False)
    assert ef._number("") == (None, False)


def test_annual_uses_model_year_and_needs_both_plants():
    days = pd.date_range("1999-11-01", "2000-10-31")
    d = pd.concat([pd.DataFrame({"plant": p, "date": days, "mgd": 10.0, "repaired": False})
                   for p in ("ina", "roger")])
    a = ef.annual(d)
    assert list(a.index) == [2000]
    assert np.isclose(a.loc[2000, "plants"], 2 * 10 * len(days) * ef.MGD_DAY_AF)
    assert ef.annual(d[d.plant == "ina"]).empty


def test_double_count_found_and_removed():
    years = 2011 - 1940
    rch = np.zeros((years, 3, 3))
    ramp = np.linspace(0, 10, years) ** 2
    rch[:, 0, 0] = ramp            # facility cell inside the outline
    rch[:, 0, 1] = 2 * ramp + 1    # same pattern, outside the outline
    rch[:, 1, 1] = np.sin(np.arange(years)) + 5  # ordinary channel cell
    cls = np.full((3, 3), "", dtype=object)
    cls[0, 0] = cls[0, 1] = cls[1, 1] = "effluent_reach"
    fac = pd.DataFrame({"row": [0], "col": [0], "name": [bi.LSCRP], "constructed": [True]})
    cells = bi.double_counted_cells(rch, cls, fac, np.ones((3, 3), bool))
    assert cells == [(0, 1)]
    dbl = bi.double_counted_af(rch, cells)
    assert dbl.loc[:1992].eq(0).all() and np.isclose(dbl.loc[2000], rch[2000 - 1940, 0, 1])
    st = pd.DataFrame({"year": [1992, 2000], "zone": "river", "term": "recharge_effluent_reach",
                       "af": [100.0, 500.0]})
    out = bi.remove_double_count(st, dbl)
    assert out.af.tolist() == [100.0, 500.0 - dbl.loc[2000]]
