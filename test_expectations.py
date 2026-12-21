"""The scoring behind pipeline.expectations_report (the report itself is a readout, not a gate)."""

import pytest

from engine import scenarios, supply
from pipeline import expectations_report as X


@pytest.mark.parametrize("diff,agrees,want", [
    (-85.0, {X.DOWN}, "agrees"),
    (30.0, {X.DOWN}, "wrong way"),
    (-0.4, {X.DOWN}, "agrees"),  # right way, under the threshold: counts since 2026-12-21
    (0.0, {X.DOWN}, "no change"),
    (0.4, {X.DOWN}, "no change"),
    (0.4, {X.SAME}, "agrees"),
    (-5.0, {X.SAME}, "unexpected change"),
    (-5.0, {X.SAME, X.DOWN}, "agrees"),
    (5.0, {X.SAME, X.DOWN}, "wrong way"),
])
def test_score(diff, agrees, want):
    assert X.score(diff, 1.0, agrees) == want


def test_every_row_and_output_has_a_quoted_cell():
    rows = list(X.ROWS.values()) + [r for r, _, _ in X.CLIMATE.values()]
    missing = [f"{c}{r}" for c, _ in X.OUTPUTS.values() for r in rows if f"{c}{r}" not in X.SHEET]
    assert missing == []


def test_today_held_restores_the_engine():
    before = supply.cap_delivery, scenarios.full_strength
    with X.today_held(steady=True):
        assert scenarios.full_strength(["P-1"])["hold_population"] == 1
        assert supply.cap_delivery("dry", True, 2050) == supply.cap_delivery("wet", False, 2030)
    assert (supply.cap_delivery, scenarios.full_strength) == before


def test_an_edited_sheet_stops_the_run(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    for code, r in X.ROWS.items():
        wb.active[f"A{r}"] = code
    for cell, (quote, _) in X.SHEET.items():
        wb.active[cell] = quote
    p = tmp_path / "s.xlsx"
    wb.save(p)
    X.check_sheet(p)
    wb.active["G4"] = "up"
    wb.save(p)
    with pytest.raises(ValueError, match="G4"):
        X.check_sheet(p)


def test_more_town_groundwater_always_pumps_more():
    """A cut in town pumping is scaled per zone, so extra demand is never hidden (fixed 2026-12-11)."""
    from engine import groundwater as gw
    rep = gw.load()["representative_run"]["middle"]
    with X.today_held(steady=True):
        base = gw.inputs([], "middle", False, rep)
        p4 = gw.inputs(["P-4"], "middle", False, rep)
    assert p4["accounts"]["groundwater"][-1] > base["accounts"]["groundwater"][-1]
    assert (p4["pumping"][-1][1:] > base["pumping"][-1][1:]).all()
