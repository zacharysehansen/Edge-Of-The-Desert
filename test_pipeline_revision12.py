import numpy as np
import pandas as pd
import pytest

from pipeline import revision12_report as r12


def _book(path, **change):
    rows = [{"Reporting Year": y, "PROGRAM": "WATER PROVIDERS", "Right Type": "LARGE MUNICIPAL PROVIDER",
             "Pumpage": 100.0 + w, "RWL_WELL_REGISTRY_ID": f"00000{w}", "NAME": "X", "Water Type": "GROUNDWATER",
             "Movement Type": "WITHDRAWAL"} for y in range(2007, 2025) for w in (1, 2)]
    rows.append(rows[0] | {"Water Type": "CAP WATER RECOVERED", "Movement Type": "RECOVERED", "Pumpage": 9999.0})
    rows[0] |= change
    pd.DataFrame(rows).to_excel(path, index=False)
    return path


def test_withdrawals_keep_only_groundwater(tmp_path):
    d = r12.withdrawals(_book(tmp_path / "a.xlsx"))
    assert len(d) == 36 and d.af.max() == 102.0


@pytest.mark.parametrize("change", [{"Pumpage": None}, {"Pumpage": -1.0}, {"RWL_WELL_REGISTRY_ID": "000000"},
                                    {"RWL_WELL_REGISTRY_ID": "000002"}])
def test_withdrawals_fail_on_a_bad_record(tmp_path, change):
    with pytest.raises(ValueError):
        r12.withdrawals(_book(tmp_path / "b.xlsx", **change))


def test_withdrawals_fail_on_a_missing_year(tmp_path):
    p = _book(tmp_path / "c.xlsx")
    d = pd.read_excel(p, dtype=str)
    d[d["Reporting Year"] != "2015"].astype({"Reporting Year": int, "Pumpage": float}).to_excel(p, index=False)
    with pytest.raises(ValueError, match="2015"):
        r12.withdrawals(p)


def test_zone_placement_keeps_the_ama_total():
    t = pd.read_csv(r12.GENERATED / "revision12_pumping.csv", index_col="year")
    assert list(t.index) == list(range(2011, 2025))
    zones = ["recharge", "urban", "river"]
    for z in zones:
        assert (t[f"new_{z}"] >= t[f"tw_{z}"] - 1).all()
    # what is left for outside the zones is the other providers' share of their own pumping
    left = t.ama_total - t[[f"new_{z}" for z in zones]].sum(axis=1)
    tw_out = t.tucson_water - t[[f"tw_{z}" for z in zones]].sum(axis=1)
    ratio = (left - tw_out) / (t.ama_total - t.tucson_water)
    assert np.allclose(ratio, ratio.iloc[0], atol=2e-3)
