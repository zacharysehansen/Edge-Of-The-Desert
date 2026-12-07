"""Ticket 03: physical recharge, credits and the zone split."""

import pandas as pd

from pipeline import recharge as r


def _dash(rows):
    return pd.DataFrame(rows, columns=["year", "basin_code", "category", "dw_water_type",
                                       "recharge_method", "dw_recharge_element", "data_source",
                                       "quantity"])


def test_physical_storage_is_delivered_minus_losses_and_ignores_credits_and_gsf():
    d = _dash([
        (2015, "TUC", "USF", "CAP", "Constructed", "Water Delivered", "ADWR", 100),
        (2015, "TUC", "USF", "CAP", "Constructed", "Evaporation Transpiration Losses", "ADWR", 3),
        (2015, "TUC", "USF", "CAP", "Constructed", "Other Losses", "ADWR", 1),
        (2015, "TUC", "USF", "CAP", "Constructed", "Cut to Aquifer", "ADWR", 5),
        (2015, "TUC", "USF", "CAP", "Constructed", "Annual Recovery", "ADWR", 50),
        (2015, "TUC", "USF", "Effluent", "Managed", "Water Delivered", "ADWR", 20),
        (2015, "TUC", "GSF", "CAP", "Not Applicable", "Water Delivered", "ADWR", 30),
        (2015, "TUC", "Credits", "Not Applicable", "Not Applicable", "Long Term Storage Credits USFs", "ADWR", 90),
    ])
    p = r.physical_storage(d).loc[2015]
    assert p.cap_constructed == 96 and p.effluent_managed == 20 and len(p) == 2
    side = r.side_series(d).loc[2015]
    assert side.gsf_delivered == 30 and side.long_term_storage_credits_usfs == 90


def test_parse_cap_lines_takes_delivered_total_not_schedule():
    text = ("Tucson @ CAVSARP   1   2   3   4   5   6   7   8   9   10   11   12   1,078   999\n"
            "Tucson @ BKW       1   1   1   1   1   1   1   1   1   1    1    1    12      12\n"
            "AWBA @ SAVSARP     0   0   0   0   0   0   0   0   0   0    0  500   500     500\n")
    rows = r.parse_cap_lines(text, 2016)
    assert [(x["code"], x["af"]) for x in rows] == [("CAVSARP", 1078), ("SAVSARP", 500)]


def test_extend_scales_cap_deliveries_and_holds_effluent():
    years = range(2011, 2020)
    phys = pd.DataFrame({"cap_constructed": [150.0] * 9, "effluent_managed": [10.0] * 9},
                        index=years)
    deliv = pd.Series([200.0] * 5 + [100.0] * 5, index=range(2015, 2025))
    out = r.extend(phys, deliv)
    assert out.attrs["cap_storage_to_delivered"] == 0.75
    assert out.attrs["ratio_years"] == (2015, 2019)
    assert out.loc[2024, "cap_constructed"] == 75 and out.loc[2024, "effluent_managed"] == 10


def test_effluent_constructed_shares_use_active_permits_and_skip_managed():
    fz = pd.DataFrame({
        "name": ["SWEETWATER", "BLACK WASH", "LOWER SANTA CRUZ RIVER MANAGED USF", "OLD"],
        "status": ["Active", "Active", "Active", "Inactive"],
        "water_type": ["Effluent"] * 4, "permitted_af": [3.0, 1.0, 50.0, 9.0],
        "zone": ["river", "recharge", "river", "urban"]})
    sh = r.effluent_constructed_shares(fz)
    assert sh.to_dict() == {"recharge": 0.25, "river": 0.75}


def test_incidental_uses_lagged_and_fills_gaps():
    rows = [(2016, "Agricultural", "Incidental Recharge", "Agricultural", "Incidental Recharge Lagged", 20.0),
            (2016, "Agricultural", "Incidental Recharge", "Agricultural", "Incidental Recharge Total", 15.0),
            (2020, "Agricultural", "Incidental Recharge", "Agricultural", "Incidental Recharge", 28.0),
            (2020, "Industrial", "Incidental Recharge", "Industrial", "Incidental Recharge", 6.0),
            (2016, "Municipal", "Incidental Recharge", "Municipal", "Incidental Recharge", 5.0),
            (2016, "Indian", "Incidental Recharge", "Indian", "Incidental Recharge", 1.0)]
    d = pd.DataFrame(rows, columns=["year", "sector", "category", "parent", "element", "af"])
    inc = r.incidental(d, years=(2016, 2020))
    assert list(inc.agricultural) == [20, 22, 24, 26, 28]
    assert (inc.industrial == 6).all()


def test_parse_facility_report_block_layout():
    from pipeline import recharge as r
    txt = """                         USF Deliveries                     Total
Tucson    AVRP
                      Total             0       0       0       0       0        0      594     1,001   866     546      90     403      3,500     3,500          0
Tucson    CAVSARP     Tucson           2,136   4,770   7,073   7,642   8,296    7,963   8,001   8,015   6,141   3,040    32     3,952    67,061    67,061         0
                      AWBA               350       0     350     350     350      350     350     350     350     350     0       350     3,500     3,500          0
                      Total            2,486   4,770   7,423   7,992   8,646    8,313   8,351   8,365   6,491   3,390    32     4,302    70,561    70,561         0
"""
    rows = {d["code"]: d["af"] for d in r.parse_facility_report(txt, 2021)}
    assert rows == {"AVRP": 3500.0, "CAVSARP": 70561.0}


def test_parse_facility_report_summary_layout():
    from pipeline import recharge as r
    txt = """             USF Delivery Month (Acre-feet)
             AVRP                          0      0      577     871       936    974     931     569     523     308     289     722      6,700         6,802          102
             CAVSARP                     3,386   6,119   7,735   7,653    4,454    60      0       0       0       0       0       7       29,414        30,890         1,476
  Tucson        AVRP       Phoenix           0       0      577     871       936    974     931     569     523     308     289   620    6,598         6,700          102
"""
    rows = {d["code"]: d["af"] for d in r.parse_facility_report(txt, 2023)}
    assert rows == {"AVRP": 6700.0, "CAVSARP": 29414.0}


def test_cap_shares_interpolate_from_2010_to_2015():
    import pandas as pd
    from pipeline import recharge as r
    fz = pd.DataFrame({"name": list(r.CAP_FACILITY_CODES.values()),
                       "zone": ["recharge", "recharge", "river", "river", "river"]})
    deliv = pd.DataFrame({"year": [2015, 2015], "code": ["CAVSARP", "LSCRP"], "af": [80.0, 20.0]})
    sh = r.cap_zone_shares_by_year(deliv, fz, pd.Series({"recharge": 0.4, "river": 0.6}), last=2015)
    assert abs(sh.loc[2011, "recharge"] - (0.8 * 0.4 + 0.2 * 0.8)) < 1e-12
    assert abs(sh.loc[2015, "recharge"] - 0.8) < 1e-12
    assert list(sh.index) == [2011, 2012, 2013, 2014, 2015]
