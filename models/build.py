"""Build the results database: python -m models.build

The file is written under a temporary name and takes its real name only after every
check passes, so nobody gets a half built file.
"""

from __future__ import annotations

import hashlib
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterable
from datetime import date
from itertools import product
from pathlib import Path

from models import totals
from models.choices import CLIMATE, ECONOMY, KINDS, POLICY, POPULATION, Combination, load_amounts
from models.results import DIRECTIONS, RESULTS, STATUSES
from models.rules import OUTCOMES, load_tests
from models.totals import WATER, YEARS

DEFAULT_PATH = Path(__file__).parent.parent / "outputs" / "edge_of_the_desert.sqlite"
ENDS = {"low": "lowest of the three cases", "middle": "middle case", "high": "highest of the three cases"}


class BuildError(RuntimeError):
    """The database did not pass its checks."""


def every_combination() -> list[Combination]:
    return [Combination(*c) for c in product(POPULATION, ECONOMY, POLICY, CLIMATE)]


def build(path: Path = DEFAULT_PATH, combinations: Iterable[Combination] | None = None,
          run: Callable = totals.run) -> Path:
    """Run every combination, check the output and write the database."""
    path = Path(path)
    combinations = every_combination() if combinations is None else list(combinations)
    ids = [c.id for c in combinations]
    if not ids:
        raise BuildError("no combinations to build")
    if len(set(ids)) != len(ids):
        raise BuildError("a combination is repeated")
    amounts = load_amounts()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".building-") as folder:
        draft = Path(folder) / path.name
        con = sqlite3.connect(draft)
        try:
            con.executescript(_schema())
            for c in combinations:
                con.execute("INSERT INTO combinations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (c.id, c.population, c.economy, c.policy, c.climate, *c.names))
                years = run(c, amounts)
                con.executemany(
                    f"INSERT INTO water VALUES (?, ?, {', '.join('?' * 3 * len(WATER))})",
                    [(c.id, y.year, *(v for name in WATER for v in y.water[name]))
                     for y in years])
                con.executemany("INSERT INTO results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                [(c.id, y.year, name, r.low, r.middle, r.high, r.direction, r.status, r.reason)
                                 for y in years for name, r in y.results.items()])
            con.executemany("INSERT INTO amounts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            [(a.name, a.value, a.low, a.high, a.unit, a.source, a.kind, a.high_eases)
                             for a in amounts.values()])
            con.executemany("INSERT INTO tests VALUES (?, ?, ?, ?, ?, ?)",
                            [(t.name, t.result, t.pass_mark, t.found, t.date, t.outcome) for t in load_tests()])
            con.executemany("INSERT INTO about VALUES (?, ?)", _about().items())
            con.commit()
            _check(con, ids)
        except sqlite3.IntegrityError as error:
            raise BuildError(f"the database refused a row: {error}") from error
        finally:
            con.close()
        draft.replace(path)
    return path


def _check(con: sqlite3.Connection, ids: list[str]) -> None:
    years: dict[str, set[int]] = {i: set() for i in ids}
    for combination, year in con.execute("SELECT combination, year FROM water"):
        years[combination].add(year)
    for i, got in years.items():
        missing = sorted(set(YEARS) - got)
        if missing:
            raise BuildError(f"{i}: water rows are missing for {missing}")
    want = len(YEARS) * len(RESULTS)
    counts = dict(con.execute("SELECT combination, count(*) FROM results GROUP BY combination"))
    for i in ids:
        if counts.get(i, 0) != want:
            raise BuildError(f"{i}: {counts.get(i, 0)} results, expected {want}")


def _schema() -> str:
    def known(column: str, choices: Iterable[str]) -> str:
        return f"{column} TEXT NOT NULL CHECK ({column} IN ({', '.join(repr(c) for c in choices)}))"

    columns = ", ".join(f"{n}_{end} REAL NOT NULL" for n in WATER for end in ENDS)
    checks = ", ".join(f"CHECK ({n}_low <= {n}_middle AND {n}_middle <= {n}_high)" for n in WATER)
    return f"""
    PRAGMA foreign_keys = ON;
    CREATE TABLE combinations (
        combination TEXT PRIMARY KEY,
        {known('population', POPULATION)},
        {known('economy', ECONOMY)},
        {known('policy', POLICY)},
        {known('climate', CLIMATE)},
        population_name TEXT NOT NULL, economy_name TEXT NOT NULL,
        policy_name TEXT NOT NULL, climate_name TEXT NOT NULL,
        UNIQUE (population, economy, policy, climate)
    ) STRICT;
    CREATE TABLE water (
        combination TEXT NOT NULL REFERENCES combinations,
        year INTEGER NOT NULL CHECK (year BETWEEN {YEARS[0]} AND {YEARS[-1]}),
        {columns},
        {checks},
        PRIMARY KEY (combination, year)
    ) STRICT;
    CREATE TABLE results (
        combination TEXT NOT NULL REFERENCES combinations,
        year INTEGER NOT NULL CHECK (year BETWEEN {YEARS[0]} AND {YEARS[-1]}),
        {known('result', RESULTS)},
        low REAL, middle REAL, high REAL,
        {known('direction', DIRECTIONS)},
        {known('status', STATUSES)},
        reason TEXT NOT NULL CHECK (reason <> ''),
        CHECK (CASE status WHEN 'number' THEN low IS NOT NULL AND high IS NOT NULL
               AND middle IS NOT NULL AND low <= middle AND middle <= high
               ELSE low IS NULL AND middle IS NULL AND high IS NULL END),
        PRIMARY KEY (combination, year, result)
    ) STRICT;
    CREATE TABLE tests (
        name TEXT PRIMARY KEY, result TEXT NOT NULL, pass_mark TEXT NOT NULL,
        found TEXT NOT NULL, date TEXT NOT NULL,
        {known('outcome', OUTCOMES)}
    ) STRICT;
    CREATE TABLE amounts (
        name TEXT PRIMARY KEY, value REAL NOT NULL, low REAL NOT NULL, high REAL NOT NULL,
        unit TEXT NOT NULL, source TEXT NOT NULL,
        {known('kind', KINDS)},
        high_eases INTEGER NOT NULL CHECK (high_eases IN (0, 1)),
        CHECK (low <= value AND value <= high)
    ) STRICT;
    CREATE TABLE about (fact TEXT PRIMARY KEY, detail TEXT NOT NULL) STRICT;
    """


def _version() -> str:
    """The same code and amounts always give the same version."""
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.*")):
        digest.update(file.name.encode() + file.read_bytes())
    return digest.hexdigest()[:10]


def _about() -> dict[str, str]:
    about = {
        "what this is": "Edge of the Desert: a made up desert town with numbers from Tucson. Not a forecast.",
        "version": _version(),
        "date built": date.today().isoformat(),
        "low, middle and high": "Each combination is run three times: an easy case, a middle case and a hard "
                                "case. Water adds up inside each case, not down the low or high columns.",
        "combinations": "One row for each combination of choices.",
        "combinations.combination": "The four choices joined by slashes. Used in the other tables.",
        "water": "One row for each combination and year: where the town's water came from.",
        "water.combination": "The combination, as in the combinations table.",
        "water.year": "Calendar year.",
        "results": "One row for each combination, year and result: the change from today's conditions held fixed.",
        "results.combination": "The combination, as in the combinations table.",
        "results.year": "Calendar year.",
        "results.result": "Which result. " + " ".join(f"{n}: {m}." for n, m in RESULTS.items()),
        "results.low": "Low end of the change. Empty when the result is direction only.",
        "results.middle": "Middle of the change. Empty when the result is direction only.",
        "results.high": "High end of the change. Empty when the result is direction only.",
        "results.direction": "up, down, no change, or unclear.",
        "results.status": "number, or direction only when no rule for it passed a test in Tucson.",
        "results.reason": "Where the number or direction comes from and what it leaves out.",
        "tests": "Every test of a rule against Tucson records, passed or failed.",
        "tests.name": "What was tested.",
        "tests.result": "The result or amount the rule is for.",
        "tests.pass_mark": "What counted as a pass, set before the test was run.",
        "tests.found": "What the test found.",
        "tests.date": "Day of the test.",
        "tests.outcome": "passed or failed.",
        "amounts": "Every amount the models use.",
        "amounts.name": "Name of the amount in the code.",
        "amounts.value": "The middle value.",
        "amounts.low": "The low value. Same as value where no range was found.",
        "amounts.high": "The high value. Same as value where no range was found.",
        "amounts.unit": "Unit of value, low and high.",
        "amounts.source": "Where the amount came from.",
        "amounts.kind": "measured or assumed.",
        "amounts.high_eases": "1 if a high value means less strain on the water supply, 0 if more.",
        "about": "Facts about this file, and what each table and column means.",
        "about.fact": "The fact, or the table or column described.",
        "about.detail": "What it is.",
    }
    for choice in ("population", "economy", "policy", "climate"):
        about[f"combinations.{choice}"] = f"Code of the {choice} choice."
        about[f"combinations.{choice}_name"] = f"Plain name of the {choice} choice."
    for name, meaning in WATER.items():
        for end, which in ENDS.items():
            about[f"water.{name}_{end}"] = f"{meaning}. The {which}."
    return about


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH))
