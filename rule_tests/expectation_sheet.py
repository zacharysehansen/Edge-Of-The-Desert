"""Does the model point the way the expectation sheet does, in 2100? By the rules in DESIGN_NOTES.md.

The sheet is a set of guesses and not a target. Growth, business and climate are judged against today's town, and water
policies in a town that keeps growing, all with 144,000 acre feet of Colorado River water. A choice that changes land is
judged on that land, and otherwise over the town. Little change and not connected both count as the sheet's "no change".
The sheet's wildlife is judged on desert birds, and along the downtown river on river birds. Its climate that keeps
today's trend is no longer in the model. Cells the sheet marks not scored are counted apart: wildfire under growth and
business, where building near town leans fires up but no rule for how much passed its test.
    python -m rule_tests.expectation_sheet
"""

from collections import Counter

import openpyxl

from models.summary import CHOICES, UNITS, cell, combination, effect

SHEET = "5P & 5E - Edge of the Desert.xlsx"
COLUMNS = {7: "groundwater", 8: "river_water", 9: "greenness", 10: "desert_birds", 11: "wildfire"}
ROWS = {4: "P-1", 5: "P-2", 6: "P-3", 7: "P-4", 8: "P-5", 9: "E-1", 10: "E-2", 11: "E-3", 12: "E-4", 13: "E-5",
        20: "dry", 21: "wetter", 23: "W-1", 24: "W-2", 25: "W-3", 26: "W-4", 27: "W-5"}
PLACE = {"P": "new homes", "P-5": "green space", "E": "new business land", "E-4": "retired farms and golf",
         "E-5": "retired farms and golf", "W-2": "downtown river", "W-5": "rain basins"}
WAY = {"up": "up", "leans up": "up", "down": "down", "leans down": "down", "little change": "no change",
       "not connected": "no change"}


def wanted(text: str, name: str) -> list[tuple[str, str]]:
    """The result and direction the cell asks for. Text this cannot read stops the script."""
    t = text.lower()
    if t.startswith("not scored"):
        return []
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


def main(river: str = "144") -> None:
    sheet = openpyxl.load_workbook(SHEET).active
    count, evidence, misses, left_out = Counter(), Counter(), [], 0
    for row, code in ROWS.items():
        chosen = CHOICES[code]
        base = combination({"population": "none"} if "policy" in chosen else {}, river)
        town, places = effect(combination(chosen, river), base)
        place = PLACE.get(code) or PLACE.get(code[0])
        local = {"desert_birds" if q.name == "river_birds" else q.name: q.result for q in places if q.place == place}
        local.pop("river_water", None)  # the river is judged as a whole
        for column, name in COLUMNS.items():
            text = str(sheet.cell(row, column).value)
            pairs = [(way, n, local.get(n, town[n])) for n, way in wanted(text, name)]
            if not pairs:
                left_out += 1
                continue
            agree = all(WAY[r.label] == way or (way == "not up" and WAY[r.label] != "up") for way, _, r in pairs)
            count[agree] += 1
            if agree:
                evidence[pairs[0][2].evidence] += 1
            else:
                shown = "; ".join(cell(n, r, UNITS.get(n, "%")) for _, n, r in pairs)
                misses.append(f"{code} | {name} | {text} | {shown}")
    print(f"{river},000 acre feet: {count[True]} of {count.total()} agree, {left_out} not scored. "
          f"Behind those that agree:", dict(evidence))
    print("\n".join(misses))


if __name__ == "__main__":
    main()
    main("72")
