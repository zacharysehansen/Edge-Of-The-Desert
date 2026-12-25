"""How far does the water table under the city move when one flow changes? From ADWR's Tucson model.

Pumping and recharge stay as in 2024 for 75 years, then one flow is changed at a time. The answer is the difference
between the two runs, in feet, averaged over the model's squares in the Tucson urban area that are more than 2 miles
from the Santa Cruz and Rillito rivers. WORKDIR is the folder rule_tests.groundwater_rerun made, OUTDIR a new one.
    python -m rule_tests.groundwater_response WORKDIR OUTDIR                 each flow on its own
    python -m rule_tests.groundwater_response WORKDIR OUTDIR combinations    whole combinations, against our rule
    python -m rule_tests.groundwater_response CURVES AVRA save               write models/ground_response.json from the
                                                                             folders of the first run and of avra_pumping
"""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import flopy
import numpy as np
import pandas as pd

from rule_tests.groundwater_rerun import (
    AVRA,
    CAVSARP,
    CELL,
    FT3,
    OTHER_STORAGE,
    PIMA_MINE,
    SAVSARP,
    SX_FARM,
    SX_PROJECT,
    adwr_wells,
    cell,
)

YEARS, STEPS, AT_ONCE = 75, 4, 10
DAYS = 365.25
SOLVER = Path(".venv/modflow/mfnwt")


def top_level(h: np.ndarray) -> np.ndarray:
    h = np.where((h < 500) | (h > 9000), np.nan, h.astype(float))
    out = h[0]
    for lower in h[1:]:
        out = np.where(np.isnan(out), lower, out)
    return out


def square(lon: float, lat: float) -> tuple[int, int]:
    r, c = cell([lon], [lat])
    return int(r[0]), int(c[0])


def middles() -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of the middle of every square of the model."""
    import pyproj
    back = pyproj.Transformer.from_crs("+proj=utm +zone=12 +ellps=GRS80 +units=us-ft", "EPSG:4326", always_xy=True)
    r, c = np.mgrid[0:130, 0:100]
    return back.transform(1488661.47638 + (c + .5) * 2640, 11494611.8537 + (129 - r + .5) * 2640)


def urban_area() -> np.ndarray:
    """The model's squares whose middle is in the Tucson urban area of the 2020 Census."""
    import shapely
    from osgeo import ogr
    ogr.UseExceptions()
    source = ogr.Open("data/raw/v5/census_ua/tl_2023_us_uac20.shp")
    found = [shapely.from_wkb(bytes(f.GetGeometryRef().ExportToWkb())) for f in source.GetLayer()
             if f.GetField("NAME20") == "Tucson, AZ"]
    if len(found) != 1:
        raise ValueError("the Tucson urban area was not found")
    return shapely.contains_xy(found[0], *middles())


def away_from_the_river() -> np.ndarray:
    """The urban squares more than 2 miles from the Santa Cruz and Rillito rivers."""
    from rule_tests.groundwater_direction import river_miles
    lon, lat = middles()
    miles = river_miles(pd.DataFrame({"lon": lon.ravel(), "lat": lat.ravel()})).reshape(lon.shape)
    return urban_area() & (miles > 2)


def under_avra(active: np.ndarray) -> np.ndarray:
    """The model's squares in Avra Valley."""
    m = np.zeros(active.shape, bool)
    m[AVRA] = True
    return m & active


def changes(active: np.ndarray, rech: np.ndarray, wet: np.ndarray) -> tuple[dict, np.ndarray]:
    """Each change as wells (layer, row, column, acre feet a year pumped) and recharge (acre feet a year by square)."""
    town = adwr_wells()
    turf = town[(town.tag == "TF") & (town.af > 0)]
    farms = town[(town.tag == "AG") & (town.af > 0)]
    town = town[town.tag.isin(["MU", "MR"])]
    layers = town.groupby(["r", "c"]).l.agg(lambda q: q.mode()[0])

    def layer(r: int, c: int) -> int:
        """The layer of the nearest town well, or the one with the most water in it where that one is nearly dry."""
        k = min((abs(i - r) + abs(j - c), v) for (i, j), v in layers.items())[1]
        return k if wet[k, r, c] >= 50 else int(np.argmax(wet[:, r, c]))
    city = pd.read_csv("data/areas/city_groundwater_wells.csv")
    if city.isna().any().any() or city.id.duplicated().any():
        raise ValueError("the list of city wells is damaged")
    r, c = (np.asarray(v) for v in cell(city.lon, city.lat))
    inside = active[r, c]
    print(f"city wells {len(city)}, in the state model's area {inside.sum()}, with "
          f"{city.pumped_af_since_2007[inside].sum() / city.pumped_af_since_2007.sum():.0%} of the pumping")
    share = (city.pumped_af_since_2007 * inside / city.pumped_af_since_2007[inside].sum()).to_numpy()
    near = active & away_from_the_river()

    def at_city(af: float) -> list:
        return [(layer(i, j), i, j, af * w) for i, j, w in zip(r, c, share, strict=True) if w > 0]
    recovery = town[(town.tag == "MR") & town.r.between(AVRA[0].start, AVRA[0].stop - 1)
                    & town.c.between(AVRA[1].start, AVRA[1].stop - 1)]

    def spread_over(mask: np.ndarray, af: float) -> np.ndarray:
        return np.where(mask & active, af / (mask & active).sum(), 0.0)

    def box(b) -> np.ndarray:
        m = np.zeros(active.shape, bool)
        m[b] = True
        return m

    def along(points: list) -> np.ndarray:
        m = np.zeros(active.shape, bool)
        for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=True):
            for f in np.linspace(0, 1, 60):
                m[square(x0 + f * (x1 - x0), y0 + f * (y1 - y0))] = True
        return m
    # The Santa Cruz below the city's treatment plants, to Trico Road
    below_plants = along([(-111.031, 32.283), (-111.095, 32.352), (-111.20, 32.425), (-111.30, 32.47)])
    far_end = along([(-111.20, 32.425), (-111.30, 32.47)])
    downtown = along([(-110.985, 32.212), (-110.990, 32.225)])
    not_rain = below_plants | np.any(
        [box(b) for b in (CAVSARP, SAVSARP, PIMA_MINE, *OTHER_STORAGE, SX_FARM, SX_PROJECT)], 0)
    natural = np.where(not_rain, 0, rech)
    print("recharge that follows rain", round(natural.sum()), "acre feet a year, under the city away from the river",
          round(natural[near].sum()))
    none = np.zeros(active.shape)
    valley = np.argwhere(under_avra(active))
    mine, plants = spread_over(box(PIMA_MINE), 10_000), spread_over(below_plants, 10_000)
    return {
        "same": ([], none),
        "city wells": (at_city(10_000), none),
        "city wells doubled": (at_city(20_000), none),
        "city wells less": (at_city(-5_000), none),
        "Pima Mine Road": ([], mine),
        "golf": ([(q.l, q.r, q.c, -10_000 * q.af / turf.af.sum()) for q in turf.itertuples()], none),
        "farms": ([(q.l, q.r, q.c, -10_000 * q.af / farms.af.sum()) for q in farms.itertuples()], none),
        "downtown release": ([], spread_over(downtown, 10_000)),
        "street basins": ([], spread_over(urban_area(), 10_000)),
        "wastewater, whole reach": ([], plants),
        "wastewater, far end": ([], spread_over(far_end, 10_000)),
        "Avra Valley wells": (
            [(q.l, q.r, q.c, 10_000 * q.af / recovery.af.sum()) for q in recovery.itertuples()], none),
        "Avra Valley new wells": ([(int(np.argmax(wet[:, i, j])), i, j, 10_000 / len(valley)) for i, j in valley], none),
        "Avra Valley storage": ([], spread_over(box(CAVSARP) | box(SAVSARP), 10_000)),
        "rain recharge": ([], .2 * natural),
        "rain recharge less": ([], -.2 * natural),
        "together": (at_city(10_000), -mine + plants - .2 * natural),
    }, near


def write(work: Path, out: Path):
    """The parts that every run shares, starting from the end of 2024."""
    m = flopy.modflow.Modflow.load("tuc4010.nam", model_ws=str(work), version="mfnwt", check=False)
    last = m.dis.nper - 1
    if last != 84:
        raise ValueError("expected the rerun to end in 2024")
    h = flopy.utils.HeadFile(str(work / "heads.hds"))
    start = h.get_data(kstpkper=h.get_kstpkper()[-1])
    active = m.bas6.ibound.array.max(0) > 0
    d, f = m.dis, flopy.modflow
    new = f.Modflow("future", version="mfnwt", model_ws=str(out))
    f.ModflowDis(new, d.nlay, d.nrow, d.ncol, YEARS, d.delr.array, d.delc.array, d.laycbd.array, d.top.array, d.botm.array,
                 [DAYS] * YEARS, [STEPS] * YEARS, 1.0, [False] * YEARS, itmuni=d.itmuni, lenuni=d.lenuni)
    strt = np.where(m.bas6.ibound.array != 0, start, m.bas6.strt.array)
    f.ModflowBas(new, ibound=m.bas6.ibound.array, strt=strt, hnoflo=m.bas6.hnoflo)
    for name in ("UPW", "NWT"):
        p = m.get_package(name)
        p.parent = new
        new.add_package(p)
    new.upw.ipakcb = 0
    f.ModflowEvt(new, nevtop=m.evt.nevtop, ipakcb=0, surf=m.evt.surf[last].array, evtr=m.evt.evtr[last].array,
                 exdp=m.evt.exdp[last].array)
    f.ModflowChd(new, stress_period_data={0: m.chd.stress_period_data[last]})
    f.ModflowOc(new, stress_period_data={(k, STEPS - 1): ["save head", "print budget"] for k in range(YEARS)})
    bottom, top = d.botm.array, np.concatenate([d.top.array[None], d.botm.array[:-1]])
    wet = np.where((m.bas6.ibound.array > 0) & (start > 500) & (start < 9000),
                   np.clip(np.minimum(start, top) - bottom, 0, None), 0)
    return (new, active, m.wel.stress_period_data[last].copy(), m.wel.options, m.rch.rech[last].array.copy(),
            m.rch.nrchop, wet)


def save(curves: Path, avra: Path) -> None:
    """Feet for 10,000 acre feet a year more water in the ground, and what Avra Valley's wells deliver."""
    answers, pumping = json.loads((curves / "answers.json").read_text()), json.loads((avra / "avra.json").read_text())
    wells, asked = ("today", "city's wells"), (10_000, 20_000, 30_000, 47_000, 80_000, 130_000)
    delivery = {"asked": [0, *asked]} | {
        key: [0, *(round(float(np.mean(pumping[f"{place} {q}"]["delivered"])), 1) for q in asked)]
        for key, place in (wells, ("valley", "whole valley"))}
    out = {"about": ABOUT}
    for name, area in (("feet", "city"), ("feet_avra", "avra")):
        a = {k: np.array(v) for k, v in answers[area].items()}
        rows = {"city wells": 2 * a["city wells less"], "wastewater near": a["wastewater, whole reach"],
                "wastewater far": a["wastewater, far end"],
                "rain recharge": (a["rain recharge"] - a["rain recharge less"]) / 2,
                "Avra Valley wells": -a["Avra Valley wells"] * 10_000 / delivery["today"][1],
                "Avra Valley new wells": -a["Avra Valley new wells"] * 10_000 / delivery["valley"][1]}
        rows |= {k: a[k] for k in ("Pima Mine Road", "golf", "farms", "downtown release", "street basins",
                                   "Avra Valley storage")}
        out[name] = {k: [round(float(q), 4) for q in v] for k, v in rows.items()}
    out["avra_delivery"] = delivery
    Path("models/ground_response.json").write_text(json.dumps(out))


ABOUT = ("Feet of change in the water table, 1 to 75 years after a lasting change of 10,000 acre feet a year more water in "
         "the ground (rain recharge: 20 percent more). feet: under the urban area more than 2 miles from the Santa Cruz "
         "and Rillito rivers. feet_avra: under Avra Valley. ADWR's Tucson model, pumping and recharge held at 2024. City "
         "wells: twice the answer to 5,000 less pumping, because the model could not deliver all of an increase at these "
         "wells. avra_delivery: acre feet a year that Avra Valley's wells deliver, on average over 75 years, for each "
         "amount asked of them. today: the city's well sites. valley: wells over all of it.")
UNITS = {"city wells": "city wells less", "wastewater near": "wastewater, whole reach",
         "wastewater far": "wastewater, far end"}
CHECKS = (("P-1", "none", "none", "today", "144"), ("today", "E-5", "none", "today", "144"),
          ("today", "none", "none", "dry", "144"), ("today", "none", "none", "today", "22"),
          ("P-1", "E-4", "W-4", "dry", "72"), ("P-4", "E-2", "W-2", "wetter", "124"),
          ("none", "none", "W-1", "today", "144"), ("today", "none", "W-5", "today", "144"),
          ("today", "none", "none", "today", "144"), ("P-1", "none", "none", "today", "72"),
          ("P-1", "none", "none", "today", "72", "valley"), ("today", "none", "none", "today", "22", "valley"),
          ("P-1", "none", "none", "today", "22"), ("P-1", "none", "none", "today", "22", "valley"),
          ("none", "none", "none", "today", "22"), ("none", "none", "none", "today", "22", "valley"),
          ("P-1", "none", "W-1", "today", "22"), ("P-1", "none", "W-1", "today", "22", "valley"))


def combination_runs(work: Path, out: Path) -> None:
    """Whole combinations in the state model, with every flow changing from year to year, against models/ground.py."""
    from models.choices import Combination, load_amounts
    from models.ground import FLOWS, flows
    from models.totals import _at, _run_case
    out.mkdir(parents=True, exist_ok=False)
    new, active, wells, options, rech, nrchop, wet = write(work, out)
    parts, near = changes(active, rech * CELL * DAYS / FT3 * active, wet)
    amounts, want, avra, got_avra, city = _at(load_amounts(), "middle"), {}, {}, {}, {}
    in_valley = under_avra(active)
    for n, choices in enumerate([None, *CHECKS]):
        by_year = np.zeros((YEARS, len(FLOWS)))
        if choices:
            years = _run_case(Combination(*choices), amounts)
            cases = [y["case"] for y in years]
            by_year = flows(cases, amounts)
            want[choices] = np.array([[c.level for c in cases], [c.avra_level for c in cases]])
            # Ask for all the town wants. The state's model delivers what it can
            at = FLOWS.index("Avra Valley new wells" if choices[-1] == "valley" else "Avra Valley wells")
            by_year[:, at] = [-y["avra_asked"] / 10_000 for y in years]
            avra[choices] = sum(y["avra_asked"] for y in years)
            got_avra[choices] = sum(y["groundwater_avra"] for y in years)
            city[choices] = sum(-c.near_wells.pumped_less for c in cases)
        well_rows, recharge = {}, {}
        for year, amount in enumerate(by_year):
            rows, more = [], rech.copy()
            for name, share in zip(FLOWS, amount, strict=True):
                some_wells, some_rech = parts[UNITS.get(name, name)]
                sign = 2 if name == "city wells" else -1 if name.startswith("Avra Valley") and "wells" in name else 1
                if name == "city wells" and share < 0:  # ask for all of it: the state's model delivers what it can
                    share = share / amounts["city_wells_deliver"]
                rows += [(k, i, j, af * sign * share) for k, i, j, af in some_wells]
                more = more + some_rech * share * FT3 / CELL / DAYS
            z = np.zeros(len(wells) + len(rows), dtype=wells.dtype).view(np.recarray)
            z[:len(wells)] = wells
            for at, (k, i, j, af) in enumerate(rows, len(wells)):
                z[at]["k"], z[at]["i"], z[at]["j"], z[at]["flux"] = k, i, j, -af * FT3 / DAYS
            well_rows[year], recharge[year] = z, more
        for p in ("WEL", "RCH"):
            if new.get_package(p) is not None:
                new.remove_package(p)
        flopy.modflow.ModflowWel(new, ipakcb=0, stress_period_data=well_rows, options=options)
        flopy.modflow.ModflowRch(new, unitnumber=41, nrchop=nrchop, ipakcb=0, rech=recharge)
        (out / f"run_{n:02d}").mkdir()
        new.change_model_ws(str(out / f"run_{n:02d}"), reset_external=True)
        new.write_input()

    def solve(n: int) -> tuple[np.ndarray, np.ndarray, float]:
        folder = out / f"run_{n:02d}"
        q = subprocess.run([str(SOLVER.resolve()), "future.nam"], cwd=folder, capture_output=True, text=True)
        if "Normal termination" not in q.stdout:
            raise RuntimeError(f"run {n}: the model stopped early: {q.stdout[-400:]}")
        h = flopy.utils.HeadFile(str(folder / "future.hds"))
        tops = [top_level(h.get_data(kstpkper=k)) for k in h.get_kstpkper()]
        text = (folder / "future.list").read_text(errors="replace")
        pumped = float(re.findall(r"WELLS\s+=\s*([\d.E+]+)", text)[-2]) / FT3
        levels = np.array([[np.nanmean(t[near]), np.nanmean(t[in_valley])] for t in tops])
        if levels.shape != (YEARS, 2) or not np.isfinite(levels).all():
            raise ValueError(f"run {n}: levels are missing")
        return levels[:, 0], levels[:, 1], pumped
    with ThreadPoolExecutor(AT_ONCE) as pool:
        levels = list(pool.map(solve, range(len(CHECKS) + 1)))
    show = [9, 24, 49, 74]
    for choices, (level, valley, pumped) in zip(CHECKS, levels[1:], strict=True):
        print("/".join(choices))
        for name, whole, ours, least, share in (("city", level - levels[0][0], want[choices][0], 2, .1),
                                                ("Avra Valley", valley - levels[0][1], want[choices][1], 15, .2)):
            gap, room = np.abs(whole - ours)[show], np.maximum(least, share * np.abs(whole[show]))
            print(f"  {name:12} years 10, 25, 50, 75: whole model {whole[show].round(1)}, our rule {ours[show].round(1)} "
                  f"{'pass' if (gap <= room).all() else 'FAIL'}")
        if avra[choices] > 5_000 * YEARS:  # what is left after the city wells' own part
            got = pumped - levels[0][2] - city[choices]
            print(f"  delivered    asked {avra[choices]:,.0f}, whole model {got:,.0f}, our rule {got_avra[choices]:,.0f} "
                  f"{'pass' if .7 <= got / got_avra[choices] <= 1.3 else 'FAIL'}")


def main(work: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    new, active, wells, options, rech, nrchop, wet = write(work, out)
    pumped = -sum(q["flux"] for q in wells) * DAYS / FT3
    print("held at 2024: pumping less inflow", round(pumped), "recharge", round((rech * active).sum() * CELL * DAYS / FT3))
    runs, near = changes(active, rech * CELL * DAYS / FT3 * active, wet)
    for name, (more_wells, more_rech) in runs.items():
        folder = out / f"run_{list(runs).index(name):02d}"
        z = np.zeros(len(wells) + len(more_wells), dtype=wells.dtype).view(np.recarray)
        z[:len(wells)] = wells
        for n, (k, i, j, af) in enumerate(more_wells, len(wells)):
            z[n]["k"], z[n]["i"], z[n]["j"], z[n]["flux"] = k, i, j, -af * FT3 / DAYS
        for p in ("WEL", "RCH"):
            if new.get_package(p) is not None:
                new.remove_package(p)
        flopy.modflow.ModflowWel(new, ipakcb=0, stress_period_data={0: z}, options=options)
        flopy.modflow.ModflowRch(new, unitnumber=41, nrchop=nrchop, ipakcb=0, rech=rech + more_rech * FT3 / CELL / DAYS)
        folder.mkdir()
        new.change_model_ws(str(folder), reset_external=True)
        new.write_input()

    def solve(name: str):
        folder = out / f"run_{list(runs).index(name):02d}"
        q = subprocess.run([str(SOLVER.resolve()), "future.nam"], cwd=folder, capture_output=True, text=True)
        if "Normal termination" not in q.stdout:
            raise RuntimeError(f"{name}: the model stopped early: {q.stdout[-400:]}")
        h = flopy.utils.HeadFile(str(folder / "future.hds"))
        tops = [top_level(h.get_data(kstpkper=k)) for k in h.get_kstpkper()]
        level = np.array([[np.nanmean(t[where]) for t in tops] for where in (near, under_avra(active))])
        whole = np.array([top_level(h.get_data(kstpkper=h.get_kstpkper()[-1]))])
        text = (folder / "future.list").read_text(errors="replace")
        out_wells = float(re.findall(r"WELLS\s+=\s*([\d.E+]+)", text)[-2])
        if level.shape != (2, YEARS) or not np.isfinite(level).all():
            raise ValueError(f"{name}: levels are missing")
        return name, level, whole, out_wells / FT3
    with ThreadPoolExecutor(AT_ONCE) as pool:
        done = {name: (level, whole, taken) for name, level, whole, taken in pool.map(solve, runs)}
    base, base_avra = done["same"][0]
    print("urban squares more than 2 miles from the river", int(near.sum()))
    print("held at 2024, feet since the first year, by year 10, 25, 50, 75:",
          [round(float(base[n - 1] - base[0]), 1) for n in (10, 25, 50, 75)])
    answers, answers_avra = {}, {}
    for name, ((level, avra), _, taken) in done.items():
        if name != "same":
            answers[name] = (level - base).round(4).tolist()
            answers_avra[name] = (avra - base_avra).round(3).tolist()
            print(f"{name:26} under Avra Valley {[round(answers_avra[name][n - 1], 1) for n in (1, 10, 25, 50, 75)]}")
            asked = sum(max(w[3], 0) for w in runs[name][0]) * YEARS
            print(f"{name:26} feet by year 1, 10, 25, 50, 75: "
                  f"{[round(answers[name][n - 1], 2) for n in (1, 10, 25, 50, 75)]}"
                  + (f"  extra pumping delivered {(taken - done['same'][2]) / asked:.0%}" if asked else ""))
    parts = np.array(answers["city wells"]) - answers["Pima Mine Road"] + answers["wastewater, whole reach"]
    parts += answers["rain recharge less"]
    print("four changes added up", parts[[9, 24, 49, 74]].round(2), "run together",
          np.array(answers["together"])[[9, 24, 49, 74]])
    (out / "answers.json").write_text(json.dumps({"city": answers, "avra": answers_avra}))


if __name__ == "__main__":
    (combination_runs if sys.argv[3:] == ["combinations"] else
     save if sys.argv[3:] == ["save"] else main)(Path(sys.argv[1]), Path(sys.argv[2]))
