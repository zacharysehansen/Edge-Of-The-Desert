"""Ticket 03: ADWR supply and demand rows to pumping per zone."""

import pandas as pd

from pipeline import ama_supply as a


def _d(rows):
    return pd.DataFrame(rows, columns=["year", "sector", "category", "parent", "element", "af"])


def test_sector_pumping_rules():
    d = _d([
        (2015, "Municipal", "Supply", "Groundwater", "Groundwater", 100),
        (2015, "Municipal", "Supply", "Groundwater", "Remediation water", 10),
        (2015, "Municipal", "Supply", "AWS Groundwater Accounting", "Excess", 50),  # not added
        (2015, "Municipal", "Supply", "CAP", "Recovered CAP", 200),
        (2015, "Industrial", "Supply", "Effluent", "Recovered Effluent", 5),
        (2015, "Agricultural", "Supply", "Groundwater", "Groundwater", 70),
        (2015, "Indian", "Supply", "Groundwater", "Groundwater", 3),
        (2015, "Industrial", "Supply", "Groundwater", "Groundwater", 40),
        (2015, "Industrial", "Demand", "Industrial", "Mining Facilities", 30),
        (2015, "Industrial", "Demand", "Industrial", "Golf Courses", 10),
    ])
    p = a.sector_pumping(d).loc[2015]
    assert p.municipal == 110 and p.municipal_recovery == 205 and p.agriculture == 73
    assert p.mining == 30 and p.industrial_other == 10


def test_zone_pumping_splits_by_shares_and_keeps_totals():
    ama = pd.DataFrame({s: [100.0, 200.0] for s in a.SECTORS}, index=pd.Index([2011, 2012], name="year"))
    st = pd.DataFrame({"year": [2006, 2006, 2007], "zone": ["urban", "", "recharge"],
                       "term": ["pumping_municipal"] * 3, "af": [30.0, 10.0, 60.0]})
    sh = a.zone_shares(st)
    zp = a.zone_pumping(ama, sh)
    m = zp[(zp.term == "pumping_municipal") & (zp.year == 2012)].set_index("zone").af
    assert m["recharge"] == 120 and m["urban"] == 60 and m[""] == 20


def test_splice_ratio_is_adwr_over_model():
    idx = pd.Index(range(1985, 2011), name="year")
    ama = pd.DataFrame({s: 3000.0 for s in a.SECTORS}, index=idx)
    model = pd.DataFrame({s: 1500.0 for s in a.SECTORS}, index=idx)
    sp = a.splice(ama, model).set_index("sector")
    assert (sp.ratio_median == 2).all() and (sp.ratio_2006_2010 == 2).all()
