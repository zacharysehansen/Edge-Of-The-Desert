"""Every choice against every outcome in 2100, written to SUMMARY.md: python -m models.summary

Growth, business and climate are compared with today's town, and water policies with a town that keeps growing, at the
same amount of Colorado River water. Each uncertain amount moves in both towns at once.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from models import results
from models.choices import CLIMATE, ECONOMY, POLICY, POPULATION, RIVER, Amount, Combination, load_amounts
from models.local import LocalResult, summarize_local
from models.results import ADDS_UP, LITTLE_CHANGE, NO_NUMBER, Case, Result, Spread, lean, make_result, spread
from models.totals import _at, _moved, _run_case

FILE = Path(__file__).parent.parent / "SUMMARY.md"
GROWING = "none"
CHOICES: dict[str, dict[str, str]] = {
    **{p: {"population": p} for p in POPULATION if p != "today"},
    **{e: {"economy": e} for e in ECONOMY if e != "none"},
    **{w: {"population": GROWING, "policy": w} for w in POLICY if w != "none"},
    **{c: {"climate": c} for c in CLIMATE if c != "today"},
}
UNITS = {"cap_used": "", "stored": "", "shortage": "", "groundwater": " ft", "river_water": ""}
WATER_COLUMNS = {"cap_used": "Colorado River water used", "stored": "Water in storage", "shortage": "Shortage",
                 "groundwater": "Groundwater under the city", "river_water": "River flow in a year"}
LAND_COLUMNS = {"greenness": "Greenness", "desert_birds": "Desert birds"}
FIRE_COLUMNS = {"wildfire": "Fires near town", "large_fires": "Large mountain fires"}


def combination(chosen: Mapping[str, str], river: str) -> Combination:
    return Combination(**{"population": "today", "economy": "none", "policy": "none", "climate": "today", **chosen},
                       river=river)


@lru_cache(maxsize=None)
def _2100(c: Combination) -> tuple[Case, dict[str, tuple[Case, Case]]]:
    amounts: dict[str, Amount] = load_amounts()
    middle = [y["case"] for y in _run_case(c, _at(amounts, "middle"))]
    return middle[-1], {n: (low[-1], high[-1]) for n, (low, high) in _moved(c, amounts, middle).items()}


def effect(c: Combination, base: Combination) -> tuple[dict[str, Result], list[LocalResult]]:
    """2100 in one town less 2100 in another, over the town and in the places only the first one changes."""
    (now, moved), (before, moved_before) = _2100(c), _2100(base)
    assumed = {n for n, a in load_amounts().items() if a.kind == "assumed"}

    def difference(name: str, rule: results.Rule, uncertain: tuple[str, ...], rules: list[str], **more) -> Result:
        found = spread(rule, now, moved, uncertain, before, moved_before)
        return make_result(name, rules, found, "", assumed, **more)

    rain = ["recharge_rain"] if (now.summer_rain, now.winter_rain) != (before.summer_rain, before.winter_rain) else []
    green = [r for r in results._green_rules(now) if r not in results._green_rules(before)]
    paved = ["birds_paving"] if now.paved != before.paved or now.basin_acres != before.basin_acres else []
    found = {
        "cap_used": difference("cap_used", lambda x: x.cap_used, results.UNCERTAIN_SUPPLY, [], adds_up=True),
        "stored": difference("stored", lambda x: x.stored, results.UNCERTAIN_SUPPLY, [], adds_up=True),
        "shortage": difference("shortage", lambda x: x.shortage, results.UNCERTAIN_SUPPLY, [], adds_up=True),
        "groundwater": difference("groundwater", lambda x: x.level, results.UNCERTAIN_GROUND, ["groundwater_urban", *rain]),
        "river_water": difference("river_water", results.river_water, results.UNCERTAIN_RIVER, [], adds_up=True,
                                  left_out=results._kept_by_basins(before) - results._kept_by_basins(now)),
        "greenness": difference("greenness", results._greenness, results.UNCERTAIN_GREEN, green),
        "desert_birds": difference("desert_birds", results._desert_birds, results.UNCERTAIN_BIRDS,
                                   paved + green + ["birds_rain"] * bool(rain)),
        "wildfire": results._wildfire(now),
        "large_fires": make_result("large_fires", ["large_fires"], Spread(now.large_fires, {}), "", assumed),
    }
    if c.climate == base.climate:  # rain and heat are the same, and only new land on the edge of town could differ
        none = make_result("large_fires", [], Spread(results.NOTHING, {}), "", assumed)
        edge, edge_before = (sum(a for a, _ in x.built_on_desert) + x.farm_acres[0] - x.farm_acres[1] for x in (now, before))
        found |= {"large_fires": none, "wildfire": lean(edge - edge_before, "") if edge != edge_before else none}
    supply = [(x.home_water_added, x.business_water_added, x.near_wells.avra_pumped, x.cap_used) for x in (now, before)]
    if supply[0] != supply[1]:  # the choice reaches the supply, even where the end is the same, as when storage is empty
        same = Result("little change", ADDS_UP, 0.0, 0.0, 0.0, "", "The same in both towns.")
        found |= {n: same for n in ("cap_used", "stored", "shortage") if found[n].label == "not connected"}
    there = {q.place for q in summarize_local(before, moved_before, assumed)}
    return found, [q for q in summarize_local(now, moved, assumed) if q.place not in there]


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


def write(path: Path = FILE) -> Path:
    amounts = load_amounts()
    water: dict[str, list[list[str]]] = {}
    land: list[list[str]] = []
    inputs: dict[str, set[str]] = {}
    for river in ("144", "72"):
        rows = []
        for code, chosen in CHOICES.items():
            base = combination({"population": GROWING} if "policy" in chosen else {}, river)
            town, places = effect(combination(chosen, river), base)
            rows.append([_name(code), *(cell(n, town[n], UNITS[n]) for n in WATER_COLUMNS)])
            for n in WATER_COLUMNS:
                inputs.setdefault(n, set()).update(i for i in town[n].inputs.split(", ") if i)
            if river == "144":
                here = {n: "; ".join(f"{q.place}: {cell(q.name, q.result, '%')}" for q in places
                                     if (n, q.name) in ((n, n), ("desert_birds", "river_birds")))
                        for n in LAND_COLUMNS}
                land.append([_name(code),
                             *(v for n in LAND_COLUMNS for v in (here[n] or "no land changes", cell(n, town[n], "%"))),
                             *(cell(n, town[n], "%") for n in FIRE_COLUMNS)])
                for n in (*LAND_COLUMNS, *FIRE_COLUMNS):
                    inputs.setdefault(n, set()).update(i for i in town[n].inputs.split(", ") if i)
        water[river] = rows
    less = {r: effect(combination({}, r), combination({}, "144"))[0] for r in RIVER if r != "144"}
    levels = [[RIVER[r], *(cell(n, town[n], UNITS[n]) for n in WATER_COLUMNS)] for r, town in less.items()]
    titles = {**WATER_COLUMNS, **LAND_COLUMNS, **FIRE_COLUMNS}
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
        "**little change**: under 1,000 acre feet, 5 feet, 5 percent for greenness and birds, or 10 "
        "percent for fires, unless the range passes that on one side. The range is in brackets.",
        "## Water, with 144,000 acre feet of Colorado River water a year", _table(head, water["144"]),
        "## Water, with 72,000 acre feet a year", _table(head, water["72"]),
        "## Less Colorado River water on its own", "Today's town, against the same town with 144,000 acre feet.",
        _table(["Colorado River water", *WATER_COLUMNS.values()], levels),
        "## Land, birds and fires", "The same at every amount of Colorado River water.",
        _table(["Choice", "Greenness, land that changes", "Greenness, whole town", "Birds, land that changes",
                "Birds, whole town", *FIRE_COLUMNS.values()], land),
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
