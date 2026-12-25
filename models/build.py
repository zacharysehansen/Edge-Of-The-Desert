"""Build the results database: python -m models.build

The file is written under a temporary name and takes its real name only after every
check passes, so nobody gets a half built file.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial
from itertools import product
from pathlib import Path

from models import totals
from models.choices import CLIMATE, ECONOMY, KINDS, POLICY, POPULATION, RIVER, WELLS, Amount, Combination, load_amounts
from models.extra import EXTRA_RUNS
from models.local import LOCAL_RESULTS, PLACES
from models.results import EVIDENCE, LABELS, LITTLE_CHANGE, NO_NUMBER, RESULTS, Result
from models.rules import OUTCOMES, load_tests
from models.totals import WATER, YEARS

DEFAULT_PATH = Path(__file__).parent.parent / "outputs" / "edge_of_the_desert.sqlite"
PROCESSES = 14
WORTH_SHARING = 100  # runs
ENDS = {"low": "lowest of the three cases", "middle": "middle case", "high": "highest of the three cases"}


class BuildError(RuntimeError):
    """The database did not pass its checks."""


def every_combination() -> list[Combination]:
    return [Combination(*c) for c in product(POPULATION, ECONOMY, POLICY, CLIMATE, RIVER, WELLS)]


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
            # The draft is thrown away if anything stops the build, so it needs no journal
            con.executescript("PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA cache_size = -1000000;")
            # The rules for each row are checked in _check, all at once, which takes a fifth of the time
            con.execute("PRAGMA ignore_check_constraints = ON")
            con.executescript(_schema())
            con.executemany("INSERT INTO combinations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [(c.id, *c.codes, *c.names) for c in combinations])
            jobs = [("", c, amounts) for c in combinations]
            for extra in EXTRA_RUNS:
                changed = extra.change(amounts)
                jobs += [(extra.name, c, changed) for c in combinations if extra.applies(c)]
            jobs.sort(key=lambda job: (job[0], job[1].id))  # in the order of the file, which is much faster to write
            notes: dict[tuple[str, str], int] = {}
            for tables in _run_all(run, jobs):
                for name, rows in tables.items():
                    if not name.endswith("water"):  # the last two columns repeat a lot, so each pair is kept once
                        rows = [(*row[:-2], notes.setdefault(row[-2:], len(notes))) for row in rows]
                    if rows:
                        con.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(rows[0]))})", rows)
            con.executemany("INSERT INTO notes VALUES (?, ?, ?)", [(n, *pair) for pair, n in notes.items()])
            con.executemany("INSERT INTO amounts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            [(a.name, a.value, a.low, a.high, a.unit, a.source, a.kind, a.high_eases)
                             for a in amounts.values()])
            con.executemany("INSERT INTO tests VALUES (?, ?, ?, ?, ?, ?, ?)",
                            [(t.name, t.rule, t.result, t.pass_mark, t.found, t.date, t.outcome) for t in load_tests()])
            con.executemany("INSERT INTO about VALUES (?, ?)", _about().items())
            con.commit()
            _check(con, combinations)
        except sqlite3.IntegrityError as error:
            raise BuildError(f"the database refused a row: {error}") from error
        finally:
            con.close()
        draft.replace(path)
    return path


def _run_all(run: Callable, jobs: list[tuple]) -> Iterator[dict[str, list[tuple]]]:
    """The rows of every run, in order. A full build uses several processes, as no run depends on another."""
    if len(jobs) < WORTH_SHARING or run is not totals.run:
        yield from (_rows(run, *job) for job in jobs)
        return
    with ProcessPoolExecutor(min(PROCESSES, os.cpu_count() or 1)) as pool:
        yield from pool.map(partial(_rows, run), *zip(*jobs, strict=True), chunksize=4, buffersize=2 * PROCESSES)


def _rows(run: Callable, extra: str, c: Combination, amounts: Mapping[str, Amount]) -> dict[str, list[tuple]]:
    """One run's rows for the main tables or, for an extra run, for the extra ones."""
    years = run(c, amounts)
    table, first = ("extra_", (extra, c.id)) if extra else ("", (c.id,))
    tables = {f"{table}water": [(*first, y.year, *(v for name in WATER for v in y.water[name])) for y in years],
              f"{table}results": [(*first, y.year, name, *_values(r)) for y in years
                                  for name, r in sorted(y.results.items())]}
    if not extra:  # the local results are kept for the main table only
        tables["local_results"] = [(c.id, y.year, q.place, q.name, q.acres, *_values(q.result)) for y in years
                                   for q in sorted(y.local, key=lambda q: (q.place, q.name))]
    return tables


def _values(r: Result) -> tuple:
    # The same few reasons repeat in every year. Interned, each is sent between processes once
    return r.label, r.evidence, r.low, r.middle, r.high, sys.intern(r.inputs), sys.intern(r.reason)


def _check(con: sqlite3.Connection, combinations: list[Combination]) -> None:
    con.execute("PRAGMA ignore_check_constraints = OFF")
    bad = con.execute("PRAGMA quick_check(1)").fetchone()[0]
    if bad != "ok":
        raise BuildError(f"the database refused a row: {bad}")
    loose = con.execute("PRAGMA foreign_key_check").fetchone()
    if loose:
        raise BuildError(f"a row in {loose[0]} points to a row in {loose[2]} that is not there")
    ids = [c.id for c in combinations]
    runs = [("", "combination", "", i) for i in ids]
    runs += [("extra_", "run || ' ' || combination", r.name + " ", c.id)
             for r in EXTRA_RUNS for c in combinations if r.applies(c)]
    years: dict[tuple[str, str], set[int]] = {(t, name + i): set() for t, _, name, i in runs}
    results = dict.fromkeys(years, 0)
    for table, key in {(t, k) for t, k, _, _ in runs}:
        for name, year in con.execute(f"SELECT {key}, year FROM {table}water"):
            years[table, name].add(year)
        for name, count in con.execute(f"SELECT {key}, count(*) FROM {table}results GROUP BY {key}"):
            results[table, name] = count
    want = len(YEARS) * len(RESULTS)
    for (table, name), got in years.items():
        missing = sorted(set(YEARS) - got)
        if missing:
            raise BuildError(f"{name}: water rows are missing for {missing}")
        if results[table, name] != want:
            raise BuildError(f"{name}: {results[table, name]} results, expected {want}")
    short = con.execute("SELECT combination, place, result, count(*) FROM local_results GROUP BY 1, 2, 3 "
                        "HAVING count(*) <> ?", (len(YEARS),)).fetchone()
    if short:
        raise BuildError(f"local results are missing years: {short}")


def _known(column: str, choices: Iterable[str]) -> str:
    return f"{column} TEXT NOT NULL CHECK ({column} IN ({', '.join(repr(c) for c in choices)}))"


_VALUES = f"""{_known('label', LABELS)},
        {_known('evidence', EVIDENCE)},
        low REAL, middle REAL, high REAL,
        note INTEGER NOT NULL REFERENCES notes,
        CHECK ((evidence = '{NO_NUMBER}') = (middle IS NULL)),
        CHECK ((low IS NULL) = (middle IS NULL) AND (high IS NULL) = (middle IS NULL)),
        CHECK (low <= middle AND middle <= high),
        CHECK (label <> 'up' OR low > 0), CHECK (label <> 'down' OR high < 0)"""


def _yearly_tables(prefix: str) -> str:
    """The water and results tables. The extra ones also name the run."""
    columns = ", ".join(f"{n}_{end} REAL NOT NULL" for n in WATER for end in ENDS)
    checks = ", ".join(f"CHECK ({n}_low <= {n}_middle AND {n}_middle <= {n}_high)" for n in WATER)
    run = _known("run", [r.name for r in EXTRA_RUNS]) + "," if prefix else ""
    key = "run, combination, year" if prefix else "combination, year"
    first = f"""{run}
        combination TEXT NOT NULL REFERENCES combinations,
        year INTEGER NOT NULL CHECK (year BETWEEN {YEARS[0]} AND {YEARS[-1]}),"""
    return f"""
    CREATE TABLE {prefix}water (
        {first}
        {columns},
        {checks},
        PRIMARY KEY ({key})
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE {prefix}results (
        {first}
        {_known('result', RESULTS)},
        {_VALUES},
        PRIMARY KEY ({key}, result)
    ) STRICT, WITHOUT ROWID;"""


def _schema() -> str:
    return f"""
    CREATE TABLE combinations (
        combination TEXT PRIMARY KEY,
        {_known('population', POPULATION)},
        {_known('economy', ECONOMY)},
        {_known('policy', POLICY)},
        {_known('climate', CLIMATE)},
        {_known('river', RIVER)},
        {_known('wells', WELLS)},
        population_name TEXT NOT NULL, economy_name TEXT NOT NULL,
        policy_name TEXT NOT NULL, climate_name TEXT NOT NULL, river_name TEXT NOT NULL,
        wells_name TEXT NOT NULL,
        UNIQUE (population, economy, policy, climate, river, wells)
    ) STRICT;
    CREATE TABLE notes (note INTEGER PRIMARY KEY, inputs TEXT NOT NULL, reason TEXT NOT NULL CHECK (reason <> '')) STRICT;
    {_yearly_tables("")}
    {_yearly_tables("extra_")}
    CREATE TABLE local_results (
        combination TEXT NOT NULL REFERENCES combinations,
        year INTEGER NOT NULL CHECK (year BETWEEN {YEARS[0]} AND {YEARS[-1]}),
        {_known('place', PLACES)},
        {_known('result', LOCAL_RESULTS)},
        acres REAL NOT NULL CHECK (acres > 0),
        {_VALUES},
        PRIMARY KEY (combination, year, place, result)
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE tests (
        name TEXT PRIMARY KEY, rule TEXT NOT NULL, result TEXT NOT NULL, pass_mark TEXT NOT NULL,
        found TEXT NOT NULL, date TEXT NOT NULL,
        {_known('outcome', OUTCOMES)}
    ) STRICT;
    CREATE TABLE amounts (
        name TEXT PRIMARY KEY, value REAL NOT NULL, low REAL NOT NULL, high REAL NOT NULL,
        unit TEXT NOT NULL, source TEXT NOT NULL,
        {_known('kind', KINDS)},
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
        "combinations.combination": "The six choices joined by slashes. Used in the other tables.",
        "water": "One row for each combination and year: where the town's water came from.",
        "water.combination": "The combination, as in the combinations table.",
        "water.year": "Calendar year.",
        "results": "One row for each combination, year and result: the change from today's conditions held fixed.",
        "results.combination": "The combination, as in the combinations table.",
        "results.year": "Calendar year.",
        "results.result": "Which result. " + " ".join(f"{n}: {m}." for n, m in RESULTS.items()),
        "results.label": "up or down: the whole range is on one side of zero. leans up or leans down: the range runs both "
                         "ways, or there is no evidence for a number and only a physical reason. little change: the middle "
                         "is under " + ", ".join(f"{v:,} for {n}" for n, v in LITTLE_CHANGE.items()) + ". If the range "
                         "passes that, it leans to the longer side. not connected: nothing chosen reaches it.",
        "results.evidence": "The lowest grade of the rules behind the number: strong, likely, or too small to matter "
                            "(the whole range of the effect is under the limit for little change). adds "
                            "up water: no rule but bookkeeping. direction only: no evidence for a number.",
        "results.low": "Low end of the change. Empty where there is no evidence for a number.",
        "results.middle": "Middle of the change. Empty where there is no evidence for a number.",
        "results.high": "High end of the change. Empty where there is no evidence for a number.",
        "results.note": "Number of the note in the notes table.",
        "notes": "The assumed inputs and the reason behind each result. Many results share one.",
        "notes.note": "Number of the note.",
        "notes.inputs": "The assumed inputs that move the result. They are in the amounts table with their ranges.",
        "notes.reason": "Where the number or direction comes from and what it leaves out.",
        "tests": "Every test of a rule against Tucson records, with its grade.",
        "tests.name": "What was tested.",
        "tests.rule": "The rule tested. A retry has the same rule as the first try.",
        "tests.result": "The result or amount the rule is for.",
        "tests.pass_mark": "What counted as a pass when the test was run. The grades came later. Where none was set, it "
                           "says so.",
        "tests.found": "What the test found.",
        "tests.date": "Day of the test.",
        "tests.outcome": "strong: on records the rule was not built on, its error was smaller than a simple guess, "
                         "with the 95 percent range above zero. likely: smaller, and in at least 80 percent of "
                         "resamples. too small to matter: the whole range of the effect is under the limit for little "
                         "change. "
                         "not supported: the rest.",
        "amounts": "Every amount the models use.",
        "amounts.name": "Name of the amount in the code.",
        "amounts.value": "The middle value.",
        "amounts.low": "The low value. Same as value where no range was found.",
        "amounts.high": "The high value. Same as value where no range was found.",
        "amounts.unit": "Unit of value, low and high.",
        "amounts.source": "Where the amount came from.",
        "amounts.kind": "measured, assumed (always with a range), or choice (a size we set).",
        "amounts.high_eases": "1 if a high value means less strain on the water supply, 0 if more.",
        "about": "Facts about this file, and what each table and column means.",
        "about.fact": "The fact, or the table or column described.",
        "about.detail": "What it is.",
    }
    about["local_results"] = ("The change over only the place that a choice changes, not the whole town. A place has rows "
                              "only in the combinations that have it. Not for the extra runs.")
    about["local_results.place"] = "Where. " + " ".join(f"{n}: {m}." for n, m in PLACES.items())
    about["local_results.result"] = "Which result. " + " ".join(f"{n}: {m}." for n, m in LOCAL_RESULTS.items())
    about["local_results.acres"] = "Size of the place that year, in the middle case."
    for column in ("combination", "year", "label", "evidence", "low", "middle", "high", "note"):
        about[f"local_results.{column}"] = about[f"results.{column}"]
    for choice in ("population", "economy", "policy", "climate", "river", "wells"):
        about[f"combinations.{choice}"] = f"Code of the {choice} choice."
        about[f"combinations.{choice}_name"] = f"Plain name of the {choice} choice."
    for name, meaning in WATER.items():
        for end, which in ENDS.items():
            about[f"water.{name}_{end}"] = f"{meaning}. The {which}."
    extra = ("The extra runs, which change one amount, in today's climate, with no water policy and no pumping past the "
             "limit. " + " ".join(f"{r.name}: {r.meaning}." for r in EXTRA_RUNS))
    for table in ("water", "results"):
        about[f"extra_{table}"] = f"{extra} Same columns as {table}, plus the run."
        about[f"extra_{table}.run"] = "Name of the extra run."
        for fact in [f for f in about if f.startswith(f"{table}.")]:
            about[f"extra_{fact}"] = about[fact]
    return about


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH))
