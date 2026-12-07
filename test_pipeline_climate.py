"""Ticket 04: season split, seasonal sums, station months, drought window."""

import numpy as np
import pandas as pd

from pipeline import climate as c, seasons


def test_model_year_and_season_split():
    assert list(seasons.model_year([2000, 2000, 2000], [10, 11, 12])) == [2000, 2001, 2001]
    assert list(seasons.season([11, 4, 5, 10])) == ["winter", "winter", "summer", "summer"]
    assert sorted(seasons.WINTER_MONTHS + seasons.SUMMER_MONTHS) == list(range(1, 13))


def _months(years, ppt=1.0, t=10.0):
    rows = [(y, m, ppt, t) for y in years for m in range(1, 13)]
    return pd.DataFrame(rows, columns=["year", "month", "ppt", "tmean"]).assign(zone="z")


def test_seasonal_sums_ppt_averages_temp_and_drops_incomplete_winter():
    s = c.seasonal(_months([2000, 2001]))
    # model year 2000 lacks Nov and Dec 1999; 2002 has only Nov and Dec 2001
    assert list(s.model_year) == [2001]
    r = s.iloc[0]
    assert r.winter_ppt == 6 and r.summer_ppt == 6 and r.winter_tmean == 10


def test_ghcn_monthly_needs_25_days():
    days = pd.date_range("2000-01-01", "2000-02-29")
    df = pd.DataFrame({"DATE": days, "PRCP": 1.0, "TMAX": 20.0, "TMIN": 10.0})
    df.loc[df.DATE.dt.month == 2, "PRCP"] = np.where(np.arange(29) < 20, 1.0, np.nan)
    m = c.ghcn_monthly(df.to_csv(index=False)).set_index("month")
    assert m.loc[1, "ppt"] == 31 and np.isnan(m.loc[2, "ppt"]) and m.loc[2, "tmean"] == 15


def test_driest_window_is_indexed_by_first_year():
    years = range(1940, 1980)
    p = {y: (100.0 if 1950 <= y <= 1954 else 300.0) for y in years}
    s = pd.DataFrame({"model_year": list(years), "zone": "z",
                      "winter_ppt": [p[y] / 2 for y in years], "summer_ppt": [p[y] / 2 for y in years]})
    assert c.driest_window(s, 5) == (1950, 1954, 100.0)
