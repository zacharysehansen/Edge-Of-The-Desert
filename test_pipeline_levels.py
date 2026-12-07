"""Ticket 01: zone assignment and the water level aggregation rule."""

import pandas as pd
import pytest
from shapely.geometry import box

from pipeline import water_levels as wl
from pipeline import zones


def _levels(rows):
    df = pd.DataFrame(rows, columns=["zone", "site", "date", "dtw_ft"])
    df["date"] = pd.to_datetime(df.date)
    return df


def test_one_value_per_well_per_year_is_the_median():
    lv = _levels([("urban", "a", "2001-01-10", 100), ("urban", "a", "2001-06-10", 104),
                  ("urban", "a", "2001-12-10", 101)])
    wy = wl.well_years(lv)
    assert len(wy) == 1 and wy.dtw_ft.iloc[0] == 101


def test_wells_that_start_and_stop_do_not_create_jumps():
    # Well a is shallow and stops after 2002; deep well b starts in 2002.
    # Both are steady, so every yearly change must be zero.
    lv = _levels([("urban", "a", "2000-01-01", 50), ("urban", "a", "2001-01-01", 50),
                  ("urban", "a", "2002-01-01", 50),
                  ("urban", "b", "2002-01-01", 300), ("urban", "b", "2003-01-01", 300),
                  ("urban", "b", "2004-01-01", 300)])
    ch = wl.well_changes(wl.well_years(lv))
    assert (ch.rise_ft == 0).all()


def test_gap_years_contribute_no_change_and_rise_is_positive():
    lv = _levels([("urban", "a", "2000-01-01", 100), ("urban", "a", "2001-01-01", 90),
                  ("urban", "a", "2005-01-01", 50)])
    ch = wl.well_changes(wl.well_years(lv))
    assert list(ch.year) == [2001] and ch.rise_ft.iloc[0] == 10


def test_zone_median_and_flag_for_too_few_wells():
    rows = []
    for i in range(6):
        rows += [("recharge", f"w{i}", "2000-01-01", 100), ("recharge", f"w{i}", "2001-01-01", 100 - i)]
    rows += [("urban", "u", "2000-01-01", 10), ("urban", "u", "2001-01-01", 12)]
    s = wl.zone_series(wl.well_changes(wl.well_years(_levels(rows))), start=2000, end=2001)
    r = s.set_index("zone").loc["recharge"]
    assert r.median_rise_ft == 2.5 and r.n_wells == 6 and not r.flagged
    u = s.set_index("zone").loc["urban"]
    assert u.flagged and u.cumulative_rise_ft == 0


def test_rise_between_skips_flagged_years():
    s = pd.DataFrame({"zone": "x", "year": [2001, 2002, 2003], "median_rise_ft": [1.0, 5.0, 2.0],
                      "flagged": [False, True, False]})
    assert wl.rise_between(s, "x", 2000, 2003) == 3.0


def test_usgs_rows_flagged_as_pumping_are_dropped(tmp_path):
    p = tmp_path / "u.jsonl"
    p.write_text(
        '{"monitoring_location_id":"USGS-321650110551201","time":"1989-03-02T12:00:00+00:00",'
        '"value":"119.6","qualifier":["Static"],"lon":-110.9,"lat":32.2}\n'
        '{"monitoring_location_id":"USGS-321650110551201","time":"1990-03-02T12:00:00+00:00",'
        '"value":"150.0","qualifier":["Above","Pumping"],"lon":-110.9,"lat":32.2}\n')
    u = wl.load_usgs(p)
    assert len(u) == 1 and u.site.iloc[0] == "321650110551201"


def test_combine_prefers_gwsi_for_the_same_well_and_date():
    g = pd.DataFrame({"site": ["1"], "date": pd.to_datetime(["2000-01-01"]), "dtw_ft": [10.0],
                      "source": ["gwsi"]})
    u = g.assign(dtw_ft=11.0, source="usgs")
    c = wl.combine(g, u)
    assert len(c) == 1 and c.source.iloc[0] == "gwsi"


def test_assign_puts_points_in_the_right_zone_or_none():
    zs = {"recharge": box(0, 0, 1, 1), "urban": box(1, 0, 2, 1), "river": box(2, 0, 3, 1)}
    got = zones.assign([0.5, 1.5, 2.5, 9.0], [0.5, 0.5, 0.5, 9.0], zs)
    assert list(got) == ["recharge", "urban", "river", ""]


def test_saved_zones_do_not_overlap_and_have_plausible_areas():
    zs = zones.load()
    a = zones.area_km2(zs)
    # Avra Valley subbasin is about 5,550 km2 and the whole Upper Santa Cruz about 4,470 km2
    assert 5000 < a["recharge"] < 5600 and 2000 < a["urban"] < 4470 and 100 < a["river"] < 800
    for x in zones.ZONES:
        for y in zones.ZONES:
            if x < y:
                # simplification for storage leaves slivers well under 1 km2
                overlap = zones.transform(zones.to_m, zs[x].intersection(zs[y])).area / 1e6
                assert overlap < 1.0
