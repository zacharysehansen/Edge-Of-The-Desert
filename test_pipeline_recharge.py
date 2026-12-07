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


def test_extend_scales_cap_by_recovery_and_holds_effluent():
    years = range(2011, 2020)
    phys = pd.DataFrame({"cap_constructed": [150.0] * 9, "effluent_managed": [10.0] * 9},
                        index=years)
    rec = pd.Series([100.0] * 9 + [120.0] * 5, index=range(2011, 2025))
    out = r.extend(phys, rec)
    assert out.attrs["cap_storage_to_recovery"] == 1.5
    assert out.loc[2024, "cap_constructed"] == 180 and out.loc[2024, "effluent_managed"] == 10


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
