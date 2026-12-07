import numpy as np
import pandas as pd

from pipeline import gravity as g


def test_report_table1_parses_unknown_and_net_zero(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text(
        " ∆S in monitored area of Avra           unknown        71,000      14,000     unknown     100,000\n"
        " ∆S in monitored area of Tucson         net 0          50,000    –178,000    –200,000     167,000\n")
    t = g.report_table1(f).set_index(["basin", "start"]).storage_change_af
    assert np.isnan(t[("Avra Valley", 2003)])
    assert t[("Tucson Basin", 2003)] == 0
    assert t[("Tucson Basin", 2011)] == -200000
    assert t[("Avra Valley", 2014)] == 100000


def test_river_network_skips_missing_and_rounded(tmp_path):
    f = tmp_path / "h.csv"
    f.write_text(
        "Station,Latitude,Longitude,Elevation,2022-03-14_g,2022-03-14_sd,2022-11-01_g,2022-11-01_sd,"
        "2023-03-27_g,2023-03-27_sd\n"
        "a,32.2,-111.0,700,979247000.0,2,979247005.0,2,979247012.77,2\n"
        "b,32.2,-111.0,700,-999,-999,1,1,979247012.0,2\n"
        "c,32.2,-111.0,700,979247000.0,2,1,1,9.79E+08,2\n")
    r = g.river_network(f)
    assert list(r.station) == ["a"]
    assert r.start.iloc[0] == 2022 and r.end.iloc[0] == 2023
    assert abs(r.dh2o_ft.iloc[0] - 1.0) < 1e-6


def test_zone_summary_standard_error_and_outside_excluded():
    st = pd.DataFrame({"network": "tucson", "start": 2016, "end": 2018,
                       "zone": ["urban", "urban", "urban", "urban", ""],
                       "dh2o_ft": [1.0, 2.0, 3.0, 4.0, 99.0]})
    s = g.zone_summary(st).iloc[0]
    assert s.n == 4 and s.mean_ft == 2.5
    assert abs(s.se_ft - np.std([1, 2, 3, 4], ddof=1) / 2) < 1e-12
