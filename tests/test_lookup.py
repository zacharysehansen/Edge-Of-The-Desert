"""The helper that pulls one combination out of the database, and the server the display talks to."""

import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from models.build import build
from models.choices import Combination
from models.lookup import LookupFailed, Results, find, parse
from models.serve import server
from models.totals import run

CELL = Combination("P-1", "none", "W-2", "dry", "72", "valley")


@pytest.fixture(scope="module")
def file(tmp_path_factory):
    today = Combination("today", "none", "none", "today", "72")
    return build(tmp_path_factory.mktemp("lookup") / "eod.sqlite", [CELL, today])


@pytest.mark.parametrize(("codes", "want"), [
    (["P-1", "72"], ("P-1", "none", "none", "today", "72", "today")),
    (["growth", "W-3", "22", "valley"], ("none", "none", "W-3", "today", "22", "valley")),
    (["dry"], ("today", "none", "none", "dry", "72", "today")),
])
def test_codes_find_the_right_combination(codes, want):
    assert find(parse(codes)).codes == want


@pytest.mark.parametrize("codes", [["P-9"], ["P-1", "P-2"], ["none"], ["today"]])
def test_an_unclear_code_is_refused(codes):
    with pytest.raises(LookupFailed):
        parse(codes)


def test_the_cell_holds_what_the_model_returns(file):
    with Results(file) as results:
        cell = results.cell(CELL)
    years = run(CELL)
    assert cell["years"] == [y.year for y in years]
    for i, y in enumerate(years):
        for name, r in y.water.items():
            assert tuple(cell["water"][name][end][i] for end in ("low", "middle", "high")) == r
        for name, r in y.results.items():
            got = cell["results"][name][i]
            assert (got["label"], got["low"], got["middle"], got["high"]) == (r.label, r.low, r.middle, r.high)
            assert cell["notes"][got["note"]] == {"inputs": r.inputs, "reason": r.reason}
        got = {(p["place"], p["result"]): p["years"][i]["middle"] for p in cell["places"]}
        assert got == {(q.place, q.name): q.result.middle for q in y.local}


def test_a_combination_that_is_not_there_is_an_error_and_not_an_empty_cell(file):
    with Results(file) as results, pytest.raises(LookupFailed, match="not in the database"):
        results.cell(find({"population": "P-5"}))


def test_today_is_todays_numbers(file):
    with Results(file) as results:
        today = results.today()
    # 762,000 people x 115 gallons a day is 98,158 acre feet a year, 7,000 of it from wells
    assert today["needed"]["value"] == pytest.approx(98_158, abs=1)
    assert today["river_used"]["value"] == pytest.approx(91_158, abs=1)
    assert (today["shortage"]["value"], today["stored"]["value"]) == (0, 500_000)
    assert all(fact["unit"] and fact["source"] for fact in today.values())


def test_a_missing_database_says_how_to_build_it(tmp_path):
    with pytest.raises(LookupFailed, match="models.build"):
        Results(tmp_path / "none.sqlite")


def test_the_server_gives_the_page_and_the_cell(file):
    display = server(file, port=0)
    threading.Thread(target=display.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{display.server_port}"
    try:
        assert b"<title>" in urlopen(base).read()
        got = json.load(urlopen(f"{base}/api/cell?population=P-1&policy=W-2&climate=dry&river=72&wells=valley"))
        assert got["id"] == CELL.id
        for bad in ("/api/cell?population=P-9", "/api/cell?color=red", "/../models/lookup.py", "/scenarios.js"):
            with pytest.raises(HTTPError) as error:
                urlopen(base + bad)
            assert error.value.code == 404
    finally:
        display.shutdown()
        display.server_close()
