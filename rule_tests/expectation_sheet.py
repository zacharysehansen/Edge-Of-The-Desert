"""Does the model point the way the expectation sheet does, in 2100? All 90 cells, by the rules in DESIGN_NOTES.md.

1. A choice that changes a place is judged in that place, and otherwise over the town.
2. Population, business and climate choices are judged against today's town. Water policies are judged in a town that
   keeps growing, against the same town without the policy.
3. Where the sheet names two places, both must agree.
Only the direction is judged, not words like slightly. The sheet's wildlife cells are judged on the number of native
bird species: how many animals there are is not modeled. The old way, over the whole town, is counted beside it.
    python -m rule_tests.expectation_sheet
"""

import math
from collections import Counter

import openpyxl

from models import results
from models.choices import Combination, load_amounts
from models.extra import EXTRA_RUNS
from models.results import Range, Result
from models.totals import _at, _moved, _run_case, run

SHEET = "5P & 5E - Edge of the Desert.xlsx"
COLUMNS = {7: "groundwater", 8: "river_water", 9: "greenness", 10: "wildlife", 11: "wildfire"}
ROWS = {4: "P-1", 5: "P-2", 6: "P-3", 7: "P-4", 8: "P-5", 9: "E-1", 10: "E-2", 11: "E-3", 12: "E-4", 13: "E-5",
        19: "middle", 20: "dry", 21: "wetter", 23: "W-1", 24: "W-2", 25: "W-3", 26: "W-4", 27: "W-5"}
PLACE = {"P-1": "new homes", "P-2": "new homes", "P-3": "new homes", "P-4": "new homes", "P-5": "green space",
         "E-1": "new business land", "E-2": "new business land", "E-3": "new business land",
         "E-4": "retired farms and golf", "E-5": "retired farms and golf", "W-2": "downtown river", "W-5": "rain basins"}
# For the second count: changes smaller than this show as no change. Set after the first count was seen.
SMALL = {"groundwater": 1.0, "river_water": 453.0, "greenness": 1.0, "wildlife": 1.0, "wildfire": 1.0, "large_fires": 1.0}
RULES = {"groundwater": (lambda c: c.level, results.UNCERTAIN_GROUND),
         "river_water": (lambda c: results.wastewater(c) + results._storm_water(c),
                         results.UNCERTAIN_RIVER + results.UNCERTAIN_STORM),
         "greenness": (results._greenness, results.UNCERTAIN_GREEN),
         "wildlife": (results._birds, results.UNCERTAIN_BIRDS),
         "wildfire": (results._fire_land, results.UNCERTAIN_FIRE)}


def wanted(text: str, name: str) -> list[tuple[str, str]]:
    """The result and direction the cell asks for. Text this cannot read stops the script."""
    t = text.lower()
    if name == "wildfire" and "increasing in mountains" in t:
        return [("large_fires", "up"), ("wildfire", "not up")]
    if "diversity" in t:
        t = t.split("diversity")[1]
    if "not increasing" in t:
        return [(name, "not up")]
    for words, way in ((("impacted", "down", "lower", "reduced"), "down"),
                       (("improved", "increasing", "up", "higher"), "up"), (("no change",), "no change")):
        if any(w in t for w in words):
            return [(name, way)]
    raise ValueError(f"cannot read the sheet's {name} cell: {text!r}")


def policy_effect(policy: str, amounts: dict) -> dict[str, Range]:
    """2100 with the policy less 2100 without it, each uncertain amount moved in both towns at once."""
    towns = []
    for chosen in (policy, "none"):
        c = Combination("none", "none", chosen, "today")
        middle = [y["case"] for y in _run_case(c, _at(amounts, "middle"))]
        towns.append((middle[-1], {n: (low[-1], high[-1]) for n, (low, high) in _moved(c, amounts, middle).items()}))
    (with_it, moved), (without, moved_without) = towns
    out = {}
    for name, (rule, uncertain) in RULES.items():
        value, down, up = rule(with_it) - rule(without), 0.0, 0.0
        for n in uncertain:
            if n in moved:
                ends = [rule(a) - rule(b) - value for a, b in zip(moved[n], moved_without[n], strict=True)]
                down, up = down + min(0.0, *ends) ** 2, up + max(0.0, *ends) ** 2
        out[name] = Range(value - math.sqrt(down), value, value + math.sqrt(up))
    return out


def judge(want: str, middle: float, small: float = 0.0) -> str:
    got = "no change" if abs(middle) <= small else "up" if middle > 0 else "down"
    if want == got or (want == "not up" and got != "up"):
        return "agree"
    if want == "no change":
        return "sheet says no change, model says a change"
    return "opposite" if got != "no change" else "sheet says a change, model says none"


def main() -> None:
    sheet = openpyxl.load_workbook(SHEET).active
    amounts = load_amounts()
    bare = next(r for r in EXTRA_RUNS if r.name == "without new green space").change(amounts)
    strict, loose, old, grades, places, misses = Counter(), Counter(), Counter(), Counter(), Counter(), []
    for row, code in ROWS.items():
        population = code if code.startswith("P") else "P-5"
        economy, policy = (code if code.startswith(k) else "none" for k in "EW")
        climate = code if code in ("middle", "dry", "wetter") else "today"
        year = run(Combination(population, economy, policy, climate), amounts if code == "P-5" else bare)[-1]
        local = {q.name: q.result for q in year.local if q.place == PLACE.get(code)}
        effect = policy_effect(code, bare) if code.startswith("W") else {}
        for column, name in COLUMNS.items():
            text = str(sheet.cell(row, column).value)
            verdicts, verdicts_loose, shown = [], [], []
            for result, way in wanted(text, name):
                town: Result = year.results[result]
                r, where = (local[result], PLACE[code]) if result in local else (effect.get(result, town), "town")
                verdicts.append(judge(way, r.middle))
                verdicts_loose.append(judge(way, r.middle, SMALL[result]))
                status = r.status if isinstance(r, Result) else town.status
                sure = "sure" if r.low > 0 or r.high < 0 else "not sure"
                shown.append(f"{result} in {where}: {r.middle:.3g} ({r.low:.3g} to {r.high:.3g}), {status}, {sure}")
                old[max([judge(way, town.middle)], key=lambda v: v != "agree")] += result != "large_fires"
            verdict = next((v for v in verdicts if v != "agree"), "agree")
            strict[verdict] += 1
            loose[next((v for v in verdicts_loose if v != "agree"), "agree")] += 1
            places["in its own place" if name in local else "over the town", verdict == "agree"] += 1
            if verdict == "agree":
                grades[shown[0].rsplit(", ", 2)[1], shown[0].rsplit(", ", 1)[1] if "no change" not in text else "zero"] += 1
            else:
                misses.append((verdict, code, name, text, "; ".join(shown)))
    for title, count in (("every change counts", strict), ("changes under 1 percent or 1 foot are no change", loose),
                         ("the old way, whole town, policies in today's town", old)):
        print(f"{title}: {count['agree']} of {count.total()} agree", {k: v for k, v in count.items() if k != "agree"})
    print("cells that agree, by grade", dict(grades))
    print("by place", dict(places))
    for m in sorted(misses):
        print(" | ".join(m))


if __name__ == "__main__":
    main()
