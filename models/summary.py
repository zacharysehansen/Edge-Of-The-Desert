"""Every choice against every outcome in 2100, written to SUMMARY.md: python -m models.summary

Growth, business and climate are compared with today's town, and water policies with a town that keeps growing, at the
same amount of Colorado River water. Each uncertain amount moves in both towns at once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from itertools import product
from pathlib import Path

from models.choices import CLIMATE, ECONOMY, POLICY, POPULATION, RIVER, WELLS, Combination, load_amounts
from models.local import LocalResult, summarize_local
from models.results import ADDS_UP, LITTLE_CHANGE, NO_NUMBER, SUPPLY_RULES, Case, Moved, Result, summarize
from models.totals import Year, _at, _moved, _run_case, run

FILE = Path(__file__).parent.parent / "SUMMARY.md"
GROWING = "none"
CHOICES: dict[str, dict[str, str]] = {
    **{p: {"population": p} for p in POPULATION if p != "today"},
    **{e: {"economy": e} for e in ECONOMY if e != "none"},
    **{w: {"population": GROWING, "policy": w} for w in POLICY if w != "none"},
    **{c: {"climate": c} for c in CLIMATE if c != "today"},
}
UNITS = {"cap_used": "", "stored": "", "shortage": "", "groundwater": " ft", "avra_groundwater": " ft", "river_water": ""}
WATER_COLUMNS = {"cap_used": "Colorado River water used", "stored": "Water in storage", "shortage": "Shortage",
                 "groundwater": "Groundwater under the city",
                 "avra_groundwater": "Groundwater under Avra Valley", "river_water": "River flow in a year"}
LAND_COLUMNS = {"greenness": "Greenness", "desert_birds": "Desert birds"}
FIRE_COLUMNS = {"wildfire": "Fires near town", "large_fires": "Large mountain fires"}


def combination(chosen: Mapping[str, str], river: str, wells: str = "today") -> Combination:
    return Combination(**{"population": "today", "economy": "none", "policy": "none", "climate": "today", **chosen},
                       river=river, wells=wells)


@lru_cache(maxsize=None)
def _every_year(c: Combination) -> tuple[list[Case], Moved]:
    """The middle case of every year, and the moved versions of 2100."""
    amounts = load_amounts()
    middle = [y["case"] for y in _run_case(c, _at(amounts, "middle"))]
    return middle, {n: (low[-1], high[-1]) for n, (low, high) in _moved(c, amounts, middle).items()}


def effect(c: Combination, base: Combination) -> tuple[dict[str, Result], list[LocalResult]]:
    """2100 in one town less 2100 in another, over the town and in the places only the first one changes."""
    (years, moved), (base_years, base_moved) = _every_year(c), _every_year(base)
    assumed = {n for n, a in load_amounts().items() if a.kind == "assumed"}
    found = summarize(years[-1], moved, assumed, base_years[-1], base_moved)
    for name, rule in SUPPLY_RULES.items():
        if found[name].label == "not connected" and [rule(x) for x in years] != [rule(x) for x in base_years]:
            found[name] = Result("little change", ADDS_UP, 0.0, 0.0, 0.0, "", "Different on the way, the same by 2100.")
    base_places = {q.place for q in summarize_local(base_years[-1], base_moved, assumed)}
    return found, [q for q in summarize_local(years[-1], moved, assumed) if q.place not in base_places]


def cell(name: str, r: Result, unit: str) -> str:
    if r.label == "not connected":
        return "not connected"
    if r.evidence == NO_NUMBER or r.low is None or r.middle is None or r.high is None:
        return f"{r.label}, no number"

    def show(v: float) -> str:
        if LITTLE_CHANGE[name] >= 1_000:
            v = round(v / 100) * 100
            return f"{v:+,.0f}" if v else "0"
        return f"{v:+.0f}" if abs(v) >= 0.5 else "0"
    return f"**{r.label}** {show(r.middle)}{unit} ({show(r.low)} to {show(r.high)})"


def _table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(row) + " |" for row in (head, ["---"] * len(head), *rows))


def _name(code: str) -> str:
    if code in CLIMATE:
        return f"{CLIMATE[code]} climate"
    name = next(kind[code] for kind in (POPULATION, ECONOMY, POLICY) if code in kind)
    return name if code == GROWING else f"{code}: {name}"


def _amount(v: float, unit: str = "") -> str:
    return f"{v:.0f}" if unit == "year" else f"{v:,.7g}"


def first_year(years: list[Year], test: Callable[[Year], bool]) -> str:
    """The first year a town meets the test in the middle case."""
    return next((str(y.year) for y in years if test(y)), "never")


def futures() -> list[list[str]]:
    """Each river future with a town that stays the same, grows as usual or grows a lot, against today's conditions."""
    rows, todays_wells = [], list[Year]()
    for river, town, wells in product(RIVER, ("today", GROWING, "P-1"), WELLS):
        years = run(combination({"population": town}, river, wells))
        end = years[-1].results
        gap = first_year(years, lambda y: y.water["shortage"].middle >= 1_000)
        if wells == "today":
            todays_wells = years
        if wells == "valley" and all(y.water["shortage"].high < 1_000 for y in todays_wells):
            continue  # today's wells are enough
        rows.append([RIVER[river].split(":")[0], POPULATION[town], WELLS[wells],
                     first_year(years, lambda y: y.water["stored"].middle < 1_000), gap,
                     *(cell(n, end[n], UNITS.get(n, "")) for n in
                       ("shortage", "over_limit", "groundwater", "avra_groundwater"))])
    return rows


def write(path: Path = FILE) -> Path:
    amounts = load_amounts()
    water: dict[str, list[list[str]]] = {}
    land: list[list[str]] = []
    inputs: dict[str, set[str]] = {}
    why: dict[tuple[str, str, str], list[str]] = {}
    titles = {**WATER_COLUMNS, **LAND_COLUMNS, **FIRE_COLUMNS}
    for river in ("144", "72"):
        rows = []
        for code, chosen in CHOICES.items():
            base = combination({"population": GROWING} if "policy" in chosen else {}, river)
            town, places = effect(combination(chosen, river), base)
            rows.append([_name(code), *(cell(n, town[n], UNITS[n]) for n in WATER_COLUMNS)])
            for n, r in [*town.items(), *((q.name, q.result) for q in places)]:
                if n == "over_limit":  # only in the towns that keep pumping, which have their own table
                    continue
                inputs.setdefault(n, set()).update(i for i in r.inputs.split(", ") if i)
                if r.evidence == NO_NUMBER:
                    kind = "Not connected" if r.label == "not connected" else "Direction only, or too small to tell"
                    why.setdefault((titles.get(n, "River birds"), kind, r.reason), []).append(code)
            if river == "144":
                here = {n: "; ".join(f"{q.place}: {cell(q.name, q.result, '%')}" for q in places
                                     if (n, q.name) in ((n, n), ("desert_birds", "river_birds")))
                        for n in LAND_COLUMNS}
                land.append([_name(code),
                             *(v for n in LAND_COLUMNS for v in (here[n] or "no land changes", cell(n, town[n], "%"))),
                             *(cell(n, town[n], "%") for n in FIRE_COLUMNS)])
        water[river] = rows
    less = {r: effect(combination({}, r), combination({}, "144"))[0] for r in RIVER if r != "144"}
    levels = [[RIVER[r], *(cell(n, town[n], UNITS[n]) for n in WATER_COLUMNS)] for r, town in less.items()]
    head = ["Choice", *WATER_COLUMNS.values()]
    parts = [
        "# What each choice does by 2100",
        "Written by `python -m models.summary`. Edge of the Desert is a made up town with Tucson's numbers. This is not a "
        "forecast.",
        "Growth, business and climate are compared with today's town. Water policies are compared with a town that keeps "
        "growing. Both sides get the same Colorado River water. Water is in acre feet, and all of it in acre feet a year "
        "except storage.",
        "**up** or **down**: the whole range points one way. **leans**: the range runs both ways, or there is only a "
        "physical reason and no number. "
        "**little change**: under 1,000 acre feet, 5 feet, 5 percent for greenness and birds, or 10 percent for fires, "
        "range included. **not connected**: nothing in the choice reaches it. The range is in brackets.",
        "## The four futures of Colorado River water", "Every future has the real cuts of 2027 and 2028. They part in 2029, "
        "and nobody can say which is likely. Against today's conditions. A town that never needs new wells is shown once."
        " Under Avra Valley the numbers before about 2060 are rough.",
        _table(["After 2028", "Town", "Wells", "Storage empty", "First year short", "Shortage in 2100",
                "Pumped past the legal limit in 2100", "Groundwater under the city in 2100",
                "Groundwater under Avra Valley in 2100"], futures()),
        "## Water, with 144,000 acre feet of Colorado River water a year", _table(head, water["144"]),
        "## Water, with 72,000 acre feet a year", _table(head, water["72"]),
        "## Less Colorado River water on its own", "Today's town, against the same town where the cuts end after 2028.",
        _table(["Colorado River water", *WATER_COLUMNS.values()], levels),
        "## Land, birds and fires", "The same at every amount of Colorado River water.",
        _table(["Choice", "Greenness, land that changes", "Greenness, whole town", "Birds, land that changes",
                "Birds, whole town", *FIRE_COLUMNS.values()], land),
        "## Why some have no number", _table(["Result", "Label", "Choices", "Reason"], [
            [title, kind, ", ".join("ordinary growth" if c == GROWING else c for c in dict.fromkeys(codes)), reason]
            for (title, kind, reason), codes in sorted(why.items())]),
        "## Assumed inputs", "No record measured these. Each has a range, and the ranges above include them.",
        _table(["Input", "Used", "Range", "Unit", "Moves"],
               [[a.name.replace("_", " "), _amount(a.value), f"{_amount(a.low)} to {_amount(a.high)}", a.unit,
                 ", ".join(titles[n] for n in titles if a.name in inputs[n])]
                for a in amounts.values() if a.kind == "assumed"]),
        "## Sizes of the choices", "We set these. They have no range.",
        _table(["Size", "Used", "Unit"], [[a.name.replace("_", " "), _amount(a.value, a.unit), a.unit]
                                          for a in amounts.values() if a.kind == "choice"]),
    ]
    path.write_text("\n\n".join(parts) + "\n")
    return path


if __name__ == "__main__":
    print(write())
