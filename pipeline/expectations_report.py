"""Compare the model's directions with the team's expectation sheet (ticket 19).

The sheet ("5P & 5E - Edge of the Desert.xlsx") is what the team expects,
written without the model. It is read here and never written. SHEET quotes
every scored cell and says which directions would agree with it; a quote that
no longer matches the sheet stops the run, so an edited cell gets read again.

    python -m pipeline.expectations_report ["path to the sheet.xlsx"]

Directions are the model's 2100 value against a baseline, on two bases:

- exhibit: business as usual under the same climate run, as the scenarios page
  shows it, in the six climate settings. The middle future without the
  megadrought is the one scored; the other five are counted.
- sheet: the sheet's own baseline, "Today's conditions held fixed". Population
  stays at 2020 to 2024, rain, heat and CAP deliveries at their 2020 to 2024
  (rain and heat: 2013 to 2032) means, for the scenario and the baseline.

The sheet's climate rows compare each future with the sheet baseline, on means
over 2071 to 2100, because a single year of one climate run is weather.

Not scored, for want of an output: natural lands, animal abundance (the bird
and mammal outputs count species, so they are scored against diversity) and
GRACE (dropped in v5). Wildfire is scored on expected fires, with the class
shown to visitors beside it.
"""

from __future__ import annotations

import contextlib
import contextlib
import copy
import csv
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import openpyxl

from engine import demand, greenness, groundwater as gw, scenarios, supply

SHEET_PATH = Path.home() / "Downloads" / "5P & 5E - Edge of the Desert.xlsx"
OUT = Path("publication/generated/expectations.csv")
UP, DOWN, SAME = "up", "down", "same"

# sheet row of each scenario and climate row
ROWS = {"P-1": 4, "P-2": 5, "P-3": 6, "P-4": 7, "P-5": 8, "E-1": 9, "E-2": 10, "E-3": 11, "E-4": 12, "E-5": 13}
CLIMATE = {"middle": (19, "middle", False), "dry+drought": (20, "dry", True), "wet": (21, "wet", False)}

# cell -> (quote, directions that agree). None: the cell states no single direction to score.
# G7, H12, H13, K12, L4, L9 to L11, L19 also changed on 2026-12-11 on evidence; the reasons are in the cells' comments.
# J5 to J7 changed in the sheet on 2026-12-11 with the team member's approval, on evidence (Tucson's desert is
# 16.7% covered by plants, other cities' 2.4%); the originals said "somewhat higher". See the cells' comments.
SHEET = {
    # groundwater, read as the water level (the sheet's "up" is good)
    "G4": ("down substantially (depends on CAP supply)", {DOWN}), "G5": ("down substantially (depends on CAP supply)", {DOWN}),
    "G6": ("down (depends on CAP supply)", {DOWN}), "G7": ("down", {DOWN}), "G8": ("up slightly", {UP}),
    "G9": ("highly impacted (tho depending on type)", {DOWN}), "G10": ("medium impacted", {DOWN}),
    "G11": ("less impacted", {DOWN}), "G12": ("improved", {UP}), "G13": ("most improved", {UP}),
    "G19": ("down", {DOWN}), "G20": ("down substantially", {DOWN}), "G21": ("up", {UP}),
    # river
    "H4": ("up", {UP}), "H5": ("up", {UP}), "H6": ("up slightly", {UP}), "H7": ("up slightly", {UP}),
    "H8": ("no change", {SAME}), "H9": ("down slightly", {DOWN}), "H10": ("no change", {SAME}),
    "H11": ("no change", {SAME}), "H12": ("no change", {SAME}), "H13": ("no change", {SAME}),
    "H19": ("down", {DOWN}), "H20": ("down substantially", {DOWN}), "H21": ("up", {UP}),
    # greenness
    "J4": ("higher - artif.", {UP}), "J5": ("somewhat lower - artificial (grass, etc.) does not make up for desert lost", {DOWN}),
    "J6": ("slightly lower - natives do not make up for desert lost", {DOWN}),
    "J7": ("slightly lower - natives do not make up for desert lost", {DOWN}),
    "J8": ("somewhat higher (in city)", {UP}), "J9": ("most reduced (buildings vs native vegetation)", {DOWN}),
    "J10": ("reduced", {DOWN}), "J11": ("reduced", {DOWN}), "J12": ("down", {DOWN}), "J13": ("down", {DOWN}),
    "J19": ("down", {DOWN}), "J20": ("down substantially", {DOWN}), "J21": ("up", {UP}),
    # wildlife, scored on diversity
    "K4": ("abundance up slightly, diversity down", {DOWN}), "K5": ("abundance up slightly, diversity down", {DOWN}),
    "K6": ("abundance up slightly, diversity down", {DOWN}), "K7": ("abundance up slightly, diversity down", {DOWN}),
    "K8": ("increased", {UP}), "K9": ("abundance down, diversity down", {DOWN}), "K10": ("somewhat reduced", {DOWN}),
    "K11": ("somewhat reduced", {DOWN}), "K12": ("abundance down slightly, diversity down slightly", {DOWN}),
    "K13": ("abundance about the same, diversity up", {UP}),
    "K19": ("down", {DOWN}), "K20": ("down substantially", {DOWN}), "K21": ("up", {UP}),
    # wildfire; "could" also agrees with no change
    "L4": ("not increasing", {SAME, DOWN}), "L5": ("not increasing", {SAME, DOWN}), "L6": ("not increasing", {SAME, DOWN}),
    "L7": ("not increasing", {SAME, DOWN}), "L8": ("could decrease", {SAME, DOWN}), "L9": ("not increasing", {SAME, DOWN}),
    "L10": ("not increasing", {SAME, DOWN}), "L11": ("not increasing", {SAME, DOWN}), "L12": ("not increasing", {SAME, DOWN}),
    "L13": ("increasing", {UP}),
    "L19": ("not increasing (drier winters grow less grass)", {SAME, DOWN}), "L20": ("increasing in mountains; desert may not increase", None),
    "L21": ("could increase (more grass fuel)", {SAME, UP}),
}

# output -> (sheet column, change that counts as "same"; the page's own thresholds, and 1 percent for fires)
OUTPUTS = {"groundwater": ("G", 1.0), "river": ("H", 500.0), "greenness": ("J", 1.0),
           "birds": ("K", 1.0), "mammals": ("K", 1.0), "wildfire": ("L", 1.0)}


def direction(diff: float, same: float) -> str:
    return SAME if abs(diff) < same else (UP if diff > 0 else DOWN)


def score(diff: float, same: float, agrees: set[str]) -> str:
    """agrees; no change; unexpected change; wrong way.

    A change the right way but under the page's threshold ("too small" until 2026-12-21) counts as agreement:
    the sheet's words give a direction and no size (user, 2026-12-21). small() tells those cells apart."""
    got = direction(diff, same)
    if got in agrees:
        return "agrees"
    if got == SAME:
        return "agrees" if small(diff, same, agrees) else "no change"
    return "unexpected change" if agrees == {SAME} else "wrong way"


def small(diff: float, same: float, agrees: set[str] | None) -> bool:
    """The right way but under the page's threshold for "same"."""
    if not agrees or SAME in agrees or direction(diff, same) != SAME:
        return False
    want = 1 if UP in agrees else -1
    return abs(diff) > 1e-9 * max(1.0, same) and np.sign(diff) == want and abs(diff) > same / 100


def wildlife(birds: str, mammals: str) -> str:
    """One score for the sheet's one wildlife cell: a wrong answer from either output counts, then agreement."""
    for s in ("wrong way", "unexpected change", "agrees"):
        if s in (birds, mammals):
            return s
    return "no change"


def check_sheet(path: Path) -> None:
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    for code, row in ROWS.items():
        if str(ws[f"A{row}"].value).strip() != code:
            raise ValueError(f"A{row} is {ws[f'A{row}'].value!r}, expected {code}")
    bad = [f"{c}: sheet {ws[c].value!r}, quoted {q!r}" for c, (q, _) in SHEET.items() if str(ws[c].value).strip() != q]
    if bad:
        raise ValueError("the sheet has changed, read these cells again:\n" + "\n".join(bad))


ENSEMBLE = False  # --ensemble: score the ensemble medians (ticket 19) and write expectations_ensemble.csv


def values(codes, future, drought, run_id) -> dict[str, np.ndarray]:
    if ENSEMBLE:
        return values_ensemble(codes, future, drought, run_id)
    x = gw.levels(codes, future, drought, run_id)
    a = x["accounts"]
    return {"groundwater": -x["depth"][:, gw.ZI["urban"]], "river": a["river_flow"],
            "greenness": a["greenness"], "birds": a["birds"],
            "mammals": a["mammals"], "wildfire": a["fire_expected"], "class": a["fire_class"]}


def values_ensemble(codes, future, drought, run_id=None) -> dict[str, np.ndarray]:
    """Median over the ensemble (engine.ensemble). The representative run in the scenario comparisons stands for
    the whole setting, so its five runs and 50 parameter sets are pooled; a climate row's run keeps its own run."""
    from engine import ensemble
    m = ensemble.members(tuple(codes), future, drought)
    runs = list(gw.load()["channel_af"][gw._key(future, drought)])
    pooled = run_id == gw.load()["representative_run"][future]
    pick = (lambda v: v) if pooled else (lambda v: v[runs.index(run_id)][None])
    med = lambda v: np.median(pick(v).reshape(-1, v.shape[-1]), axis=0)
    return {"groundwater": -med(m["urban_groundwater"]), "river": med(m["river"]), "greenness": med(m["greenness"]),
            "birds": med(m["birds"]), "mammals": med(m["mammals"]), "wildfire": med(m["fire_expected"]),
            "class": med(m["wildfire"])}


def differences(scen, base, window) -> dict[str, float]:
    m = lambda v: float(np.mean(v[window]))
    d = {k: m(scen[k]) - m(base[k]) for k in scen}
    d["wildfire"] = 100.0 * d["wildfire"] / m(base["wildfire"])  # percent of expected fires
    return d


@contextmanager
def today_held(steady: bool):
    """Hold the population for every run, and with *steady* the climate and CAP deliveries too."""
    saved = (scenarios.full_strength, demand.climate, greenness.climate, supply.cap_delivery, gw.load)
    d = copy.deepcopy(gw.load())
    n = len(d["years"])
    zeros, ones = np.zeros(n), np.ones(n)

    def full(codes):
        return saved[0](codes) | {"hold_population": 1.0}
    scenarios.full_strength = full
    if steady:
        for runs in d["channel_af"].values():
            for r in runs:
                runs[r] = [list(d["base_channel_af"])] * n
        gw.load = lambda: d
        demand.climate = lambda *a: {"dtemp_f": zeros, "drain_in": zeros}
        greenness.climate = lambda *a: {"dtemp_f": zeros, "summer_rain_ratio": ones, "winter_rain_ratio": ones}
        supply.cap_delivery = lambda *a, **k: d["town"]["cap_delivered_af"]
    try:
        yield
    finally:
        scenarios.full_strength, demand.climate, greenness.climate, supply.cap_delivery, gw.load = saved


@contextlib.contextmanager
def cooler(on: bool):
    """The sheet's "Non-drought environment" names no heat: the wet future's rain at 2020 to 2024 temperature
    (decided 2026-12-11; the wet future's runs are 0.4 to 3.9 F warmer)."""
    saved = (demand.climate, greenness.climate)
    if on:
        demand.climate = lambda *a: saved[0](*a) | {"dtemp_f": np.zeros_like(saved[0](*a)["dtemp_f"])}
        greenness.climate = lambda *a: saved[1](*a) | {"dtemp_f": np.zeros_like(saved[1](*a)["dtemp_f"])}
    try:
        yield
    finally:
        demand.climate, greenness.climate = saved


def compute() -> tuple[dict, dict, dict]:
    last, late = slice(-1, None), slice(-30, None)
    rep = gw.load()["representative_run"]
    settings = [(f, d) for f in ("dry", "middle", "wet") for d in (False, True)]
    exhibit = {}
    for f, d in settings:
        base = values([], f, d, rep[f])
        for c in ROWS:
            exhibit[c, f, d] = differences(values([c], f, d, rep[f]), base, last)
    with today_held(steady=True):
        steady = values([], "middle", False, rep["middle"])
        sheet = {c: differences(values([c], "middle", False, rep["middle"]), steady, last) for c in ROWS}
    with today_held(steady=False):
        # the mean of the future's five climate runs, since one run's last 30 years can go against its future
        climate = {}
        for k, (_, f, d) in CLIMATE.items():
            with cooler(k == "wet"):
                each = [differences(values([], f, d, r), steady, late) for r in gw.load()["channel_af"][gw._key(f, d)]]
            climate[k] = {o: sum(e[o] for e in each) / len(each) for o in each[0]}
    return exhibit, sheet, climate


def main() -> None:
    global ENSEMBLE, OUT
    args = [a for a in sys.argv[1:] if a != "--ensemble"]
    if "--ensemble" in sys.argv[1:]:
        ENSEMBLE, OUT = True, OUT.with_name("expectations_ensemble.csv")
    path = Path(args[0]) if args else SHEET_PATH
    check_sheet(path)
    exhibit, sheet, climate = compute()
    settings = sorted({k[1:] for k in exhibit})
    rows = []
    for out, (col, same) in OUTPUTS.items():
        for c, r in ROWS.items():
            quote, agrees = SHEET[f"{col}{r}"]
            e = exhibit[c, "middle", False][out]
            n = sum(score(exhibit[(c, *s)][out], same, agrees) == "agrees" for s in settings)
            nm = gw.not_modeled([c]).get(out, {}).get("only", False)
            rows.append([c, out, quote, f"{e:.2f}", score(e, same, agrees), n,
                         f"{sheet[c][out]:.2f}", score(sheet[c][out], same, agrees), small(e, same, agrees), nm])
        for k, (r, _, _) in CLIMATE.items():
            quote, agrees = SHEET[f"{col}{r}"]
            e = climate[k][out]
            rows.append([k, out, quote, "", "", "", f"{e:.2f}",
                         "not scored" if agrees is None else score(e, same, agrees), "", ""])
    head = ["row", "output", "sheet_says", "exhibit_change", "exhibit_score", "exhibit_settings_agreeing_of_6",
            "sheet_baseline_change", "sheet_baseline_score", "exhibit_under_threshold",
            "not_modeled"]
    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    for r in rows:
        print(f"{r[0]:12}{r[1]:12}{r[2][:44]:46}{r[3]:>8} {r[4]:18}{r[5]!s:>2} |{r[6]:>8} {r[7]}")
    pol = [r for r in rows if r[0] in ROWS and r[1] not in ("birds", "mammals")]
    by = {(r[0], r[1]): r for r in rows}
    for c in ROWS:  # the sheet has one wildlife cell, so birds and mammals share one score
        b, m = by[c, "birds"], by[c, "mammals"]
        pol.append([c, "wildlife", b[2], "", wildlife(b[4], m[4]), "", "", wildlife(b[7], m[7])])
    print("\nexhibit basis, scenarios:", dict(Counter(r[4] for r in pol)), "of", len(pol))
    print("sheet basis, scenarios:  ", dict(Counter(r[7] for r in pol)), "of", len(pol))
    modeled = [r for r in pol if r[1] == "wildlife" or not by[r[0], r[1]][9]]
    print("  leaving out cells the model has no pathway for:", dict(Counter(r[4] for r in modeled)), "of", len(modeled))
    need = [r for r in pol if SAME not in SHEET[f"{ {**{k: v[0] for k, v in OUTPUTS.items()}, 'wildlife': 'K'}[r[1]]}{ROWS[r[0]]}"][1]]
    print("  where the sheet expects a change:", dict(Counter(r[4] for r in need)), "of", len(need))
    clim = [r for r in rows if r[0] in CLIMATE and r[1] not in ("birds", "mammals")]
    for k in CLIMATE:  # one wildlife cell, as for the scenarios
        clim.append([k, "wildlife", "", "", "", "", "", wildlife(by[k, "birds"][7], by[k, "mammals"][7])])
    print("climate rows:            ", dict(Counter(r[7] for r in clim)), "of", len(clim))
    for o in ("groundwater", "river", "greenness", "wildlife", "wildfire"):
        print(f"  {o:12}", "exhibit", dict(Counter(r[4] for r in pol if r[1] == o)),
              "| sheet", dict(Counter(r[7] for r in pol if r[1] == o)))
    print("\nsheet's order, worst to best for groundwater (exhibit, sheet basis):")
    for fam in (["P-1", "P-2", "P-3", "P-4", "P-5"], ["E-1", "E-2", "E-3", "E-4", "E-5"]):
        print("  ", fam, [round(exhibit[c, "middle", False]["groundwater"], 1) for c in fam],
              [round(sheet[c]["groundwater"], 1) for c in fam])


if __name__ == "__main__":
    main()
