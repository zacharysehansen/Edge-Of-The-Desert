"""The build: one command, one SQLite file, and it stops on anything wrong."""

import sqlite3
from dataclasses import replace

import pytest

from models.build import BuildError, build
from models.choices import AmountError, Combination, load_amounts
from models.totals import run

TODAY = Combination("today", "none", "none", "today")


def rows(path, sql):
    con = sqlite3.connect(path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_file_holds_every_year_and_matches_the_entry_point(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    got = rows(path, "SELECT year, needed_low, needed_middle, needed_high, stored_middle "
                     "FROM water ORDER BY year")
    want = [(y.year, *y.water["needed"], y.water["stored"].middle) for y in run(TODAY)]
    assert [r[0] for r in got] == list(range(2026, 2101))
    assert got == want


def test_repeated_combination_stops_the_build_and_leaves_no_file(tmp_path):
    with pytest.raises(BuildError, match="repeated"):
        build(tmp_path / "eod.sqlite", [TODAY, TODAY])
    assert list(tmp_path.iterdir()) == []


def test_missing_year_stops_the_build_and_keeps_the_last_good_file(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    before = path.read_bytes()
    with pytest.raises(BuildError, match="missing"):
        build(path, [TODAY], run=lambda c, a: run(c, a)[:-1])
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["eod.sqlite"]


def test_unknown_choice_is_refused():
    with pytest.raises(ValueError, match="P-9"):
        Combination("P-9", "none", "none", "today")


def test_the_file_itself_refuses_bad_rows(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    con = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO combinations VALUES "
                    "('x', 'P-9', 'none', 'none', 'today', '144', 'today', 'a', 'b', 'c', 'd', 'e', 'f')")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO water SELECT * FROM water LIMIT 1")
    con.close()


@pytest.mark.parametrize("damage", [{"low": 9e9}, {"label": "unclear"}, {"middle": None}, {"evidence": "direction only"}])
def test_a_bad_result_stops_the_build(tmp_path, damage):
    def broken(c, a):
        years = run(c, a)
        years[-1].results["stored"] = replace(years[-1].results["stored"], **damage)
        return years
    with pytest.raises(BuildError, match="refused a row"):
        build(tmp_path / "eod.sqlite", [TODAY], run=broken)
    assert list(tmp_path.iterdir()) == []


def test_amounts_carry_unit_source_and_kind(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    got = rows(path, "SELECT name, value, low, high, unit, source, kind FROM amounts")
    assert len(got) == len(load_amounts())
    for name, value, low, high, unit, source, kind in got:
        assert low <= value <= high, name
        assert unit and source, name
        assert kind in ("measured", "assumed", "choice"), name
        assert kind != "assumed" or low < high, name


def test_every_table_and_column_is_described(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    about = dict(rows(path, "SELECT fact, detail FROM about"))
    assert about["version"] and about["date built"]
    for (table,) in rows(path, "SELECT name FROM sqlite_master WHERE type = 'table'"):
        assert about[table]
        for column in rows(path, f"PRAGMA table_info({table})"):
            assert about[f"{table}.{column[1]}"]


def test_a_broken_amounts_file_stops_with_a_clear_error(tmp_path):
    bad = tmp_path / "amounts.toml"
    bad.write_text('[people_today]\nvalue = 5\nlow = 6\nhigh = 7\n'
                   'unit = "people"\nsource = "x"\nkind = "measured"\n')
    with pytest.raises(AmountError, match="people_today"):
        load_amounts(bad)
    bad.write_text('[people_today]\nvalue = 5\nunit = "people"\nsource = ""\nkind = "measured"\n')
    with pytest.raises(AmountError, match="source"):
        load_amounts(bad)


def test_an_empty_build_stops_and_keeps_the_last_good_file(tmp_path):
    path = build(tmp_path / "eod.sqlite", [TODAY])
    before = path.read_bytes()
    with pytest.raises(BuildError, match="no combinations"):
        build(path, [])
    assert path.read_bytes() == before


@pytest.mark.parametrize("line", [
    'value = "abc"', "value = true", "value = inf", "value = nan", "value = [1]",
    'value = 1\nlow = ""', 'value = 1\nhigh_eases = "no"', "value = 1\nhihg = 2",
])
def test_a_malformed_amount_is_named_in_the_error(tmp_path, line):
    bad = tmp_path / "amounts.toml"
    bad.write_text(f'[farm_use]\n{line}\nunit = "acre feet"\nsource = "x"\nkind = "measured"\n')
    with pytest.raises(AmountError, match="farm_use"):
        load_amounts(bad)


def test_the_full_build_has_exactly_the_expected_rows(tmp_path):
    path = build(tmp_path / "eod.sqlite")
    assert rows(path, "SELECT count(*) FROM combinations") == [(6_048,)]
    assert rows(path, "SELECT count(*), count(DISTINCT combination || year) FROM water") == [(453_600, 453_600)]
    assert rows(path, "SELECT count(*) FROM results") == [(453_600 * 11,)]
    assert rows(path, "SELECT count(*) FROM results WHERE label NOT IN "
                      "('up', 'down', 'leans up', 'leans down', 'little change', 'not connected')") == [(0,)]
