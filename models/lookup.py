"""Pull one combination out of the results database. The display uses this, and so can you.

    python -m models.lookup                              how things are today
    python -m models.lookup P-1 72                       every result in 2100 for P-1 after a large cut
    python -m models.lookup P-1 72 valley --year 2060    the same with new wells, in 2060
    python -m models.lookup P-1 72 --result shortage     one result, with its reason

Codes: growth, P-1 to P-5; E-1 to E-5; W-1 to W-5; wetter or dry; 144, 124, 72 or 22; valley. What you leave out stays as
it is today, and river water is the large cut, 72.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from models.build import DEFAULT_PATH
from models.choices import CLIMATE, ECONOMY, POLICY, POPULATION, RIVER, WELLS, Combination
from models.results import RESULTS
from models.totals import WATER, YEARS

GROUPS = {"population": POPULATION, "economy": ECONOMY, "policy": POLICY, "climate": CLIMATE, "river": RIVER, "wells": WELLS}
UNCHOSEN = {"population": "today", "economy": "none", "policy": "none", "climate": "today", "river": "72", "wells": "today"}
GROWTH = "growth"  # what the code "none" means for population: the town grows as usual
# Counts behind the fire rules, which are not in the amounts table
FIRES = {
    "wildfire": (245 / 33, "245 fires of 10 acres or more in town or within 20 km, 1992 to 2024"),
    "large_fires": (190 / 41, "190 fires of 1,000 acres or more within 100 km, 1984 to 2024"),
}


class LookupFailed(LookupError):
    """The database is missing, or it does not hold what was asked for."""


def parse(codes: Iterable[str]) -> dict[str, str]:
    """The settings that some codes stand for. Each setting can be chosen once."""
    where = {code: group for group, known in GROUPS.items() for code in known if code != UNCHOSEN[group] or group == "river"}
    del where["none"]
    where[GROWTH] = "population"
    chosen: dict[str, str] = {}
    for code in codes:
        if code not in where:
            raise LookupFailed(f"unknown choice {code!r}. Use one of {', '.join(where)}")
        if where[code] in chosen:
            raise LookupFailed(f"two choices for {where[code]}")
        chosen[where[code]] = "none" if code == GROWTH else code
    return chosen


def find(chosen: Mapping[str, str]) -> Combination:
    """The combination with these settings, and today's for the rest."""
    unknown = set(chosen) - set(GROUPS)
    if unknown:
        raise LookupFailed(f"unknown setting {', '.join(sorted(unknown))}")
    try:
        return Combination(**{**UNCHOSEN, **chosen})
    except ValueError as error:
        raise LookupFailed(str(error)) from error


class Results:
    """The database, opened for reading only."""

    def __init__(self, path: Path = DEFAULT_PATH):
        if not Path(path).is_file():
            raise LookupFailed(f"{path} is not there. Build it with: python -m models.build")
        self.con = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)

    def __enter__(self) -> Results:
        return self

    def __exit__(self, *_) -> None:
        self.con.close()

    def choices(self) -> dict[str, dict[str, str]]:
        """Every setting's codes and plain names, in order."""
        out = {}
        for group, known in GROUPS.items():
            names = dict(self.con.execute(f"SELECT DISTINCT {group}, {group}_name FROM combinations"))
            out[group] = {code: names[code] for code in known if code in names}
        return out

    def cell(self, c: Combination) -> dict[str, Any]:
        """Everything about one combination, a list of 75 years for each number."""
        columns = [f"{name}_{end}" for name in WATER for end in ("low", "middle", "high")]
        water = self.con.execute(f"SELECT year, {', '.join(columns)} FROM water WHERE combination = ? ORDER BY year",
                                 (c.id,)).fetchall()
        self._whole(c, [row[0] for row in water])
        series = dict(zip(columns, map(list, zip(*(row[1:] for row in water), strict=True)), strict=True))
        results: dict[str, list[dict]] = {name: [] for name in RESULTS}
        notes: dict[int, dict[str, str]] = {}
        for name, *row, note, inputs, reason in self.con.execute(
                "SELECT result, label, evidence, low, middle, high, note, inputs, reason FROM results "
                "JOIN notes USING (note) WHERE combination = ? ORDER BY year", (c.id,)):
            results[name].append(
                dict(zip(("label", "evidence", "low", "middle", "high"), row, strict=True)) | {"note": note})
            notes[note] = {"inputs": inputs, "reason": reason}
        places: dict[tuple[str, str], list[dict]] = {}
        for place, name, *row, note, inputs, reason in self.con.execute(
                "SELECT place, result, acres, label, evidence, low, middle, high, note, inputs, reason FROM local_results "
                "JOIN notes USING (note) WHERE combination = ? ORDER BY year", (c.id,)):
            places.setdefault((place, name), []).append(
                dict(zip(("acres", "label", "evidence", "low", "middle", "high"), row, strict=True)) | {"note": note})
            notes[note] = {"inputs": inputs, "reason": reason}
        for rows in (*results.values(), *places.values()):
            if len(rows) != len(YEARS):
                raise LookupFailed(f"{c.id}: {len(rows)} years of a result, expected {len(YEARS)}")
        return {
            "id": c.id,
            "chosen": dict(zip(GROUPS, c.codes, strict=True)),
            "names": dict(zip(GROUPS, c.names, strict=True)),
            "years": list(YEARS),
            "water": {name: {end: series[f"{name}_{end}"] for end in ("low", "middle", "high")} for name in WATER},
            "results": results,
            "places": [{"place": place, "result": name, "years": rows} for (place, name), rows in places.items()],
            "notes": notes,
        }

    def today(self) -> dict[str, dict[str, Any]]:
        """How things are now, before anything is chosen. Each number has its unit and source."""
        amounts = {name: (value, source)
                   for name, value, source in self.con.execute("SELECT name, value, source FROM amounts")}

        def a(name: str) -> float:
            if name not in amounts:
                raise LookupFailed(f"the database has no amount called {name}")
            return amounts[name][0]
        need = a("people_today") * (a("home_use") + a("other_use")) * 365 / 325_851
        wells = a("city_groundwater_today")
        treated = a("people_today") * a("home_use") * 365 / 325_851 * a("wastewater_share") * a("wastewater_to_river")
        facts = {
            "people": (a("people_today"), "people", amounts["people_today"][1]),
            "needed": (need, "acre feet a year", "People times gallons a day, from Tucson Water and state records"),
            "river": (a("river_right"), "acre feet a year", amounts["river_right"][1]),
            "river_used": (need - wells, "acre feet a year", "What the town needs, less what its wells pump"),
            "groundwater": (wells, "acre feet a year", amounts["city_groundwater_today"][1]),
            "shortage": (0.0, "acre feet a year", "Supply covers the need today"),
            "stored": (a("stored_today"), "acre feet", amounts["stored_today"][1]),
            "avra_depth": (a("avra_depth_today"), "feet down", amounts["avra_depth_today"][1]),
            "river_water": (treated + a("storm_water_summer") + a("storm_water_winter"), "acre feet a year",
                            "Treated wastewater, and storm water in an average year"),
            "greenness": (a("green_town"), "on a scale from 0 to 1", amounts["green_town"][1]),
            **{name: (value, "a year", source) for name, (value, source) in FIRES.items()},
        }
        return {name: {"value": value, "unit": unit, "source": source} for name, (value, unit, source) in facts.items()}

    def _whole(self, c: Combination, years: list[int]) -> None:
        if not years:
            raise LookupFailed(f"{c.id} is not in the database")
        if years != list(YEARS):
            raise LookupFailed(f"{c.id}: {len(years)} years of water, expected {len(YEARS)}")


def show(row: Mapping[str, Any]) -> str:
    if row["middle"] is None:
        return f"{row['label']}, no number"
    return f"{row['label']}  {row['middle']:+,.1f}  ({row['low']:+,.1f} to {row['high']:+,.1f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("codes", nargs="*", metavar="CODE")
    parser.add_argument("--year", type=int, default=YEARS[-1], choices=YEARS, metavar="YEAR")
    parser.add_argument("--result", choices=RESULTS)
    parser.add_argument("--json", action="store_true", help="everything the display gets")
    asked = parser.parse_args()
    try:
        with Results() as results:
            if not asked.codes:
                today = results.today()
                print(json.dumps(today) if asked.json else "\n".join(
                    f"{name:12} {fact['value']:>12,.1f} {fact['unit']}" for name, fact in today.items()))
                return
            cell = results.cell(find(parse(asked.codes)))
    except LookupFailed as error:
        parser.error(str(error))
    if asked.json:
        print(json.dumps(cell))
        return
    at = asked.year - YEARS[0]
    print(f"{cell['id']}, {asked.year}, change from today")
    for name in [asked.result] if asked.result else RESULTS:
        row = cell["results"][name][at]
        print(f"  {name:17} {show(row)}")
        if asked.result:
            print(f"  {cell['notes'][row['note']]['reason']}")


if __name__ == "__main__":
    main()
