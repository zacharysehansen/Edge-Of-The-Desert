"""The town's urban greenness, 2026 to 2100 (ticket 14).

Revised 2026-12-11 (pipeline/plant_cover.py). Weather moves NDVI linearly from
its 2020 to 2024 mean, with responses fitted on yearly changes in six desert
cities. Land built on takes the measured change in plant cover of desert built
on at its density in desert cities. Both enter one index, today = 100.

Retired golf courses change the town's NDVI directly (methodology, "Golf
courses, fixed before building"): the retired share of the golf area takes the
NDVI of desert scrub or of developed land in place of golf turf.

Data: ``greenness_data.json`` (pipeline/greenness_report.py),
``growth_data.json`` and
``golf_data.json`` (pipeline/golf_report.py).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).with_name("greenness_data.json")
GROWTH_PATH = Path(__file__).with_name("growth_data.json")
GOLF_PATH = Path(__file__).with_name("golf_data.json")


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(DATA_PATH.read_text())


@lru_cache(maxsize=1)
def growth_data() -> dict:
    return json.loads(GROWTH_PATH.read_text())


def climate(future: str, drought: bool, run_id: str) -> dict:
    """Temperature change (F) and summer and winter rain ratios for one climate run, by year from 2026."""
    return load()["climate"][f"{future}|{'on' if drought else 'off'}"][run_id]


def inputs(levers: dict, green_gpcd: float, dtemp_f: float = 0.0,
           summer_ratio: float = 1.0, winter_ratio: float = 1.0) -> dict:
    d = load()
    b = d["base_inputs"]
    imp = b["impervious"] + 100.0 * levers.get("impervious_acres", 0.0) / d["urban_area_acres"]
    return {"gpcd": green_gpcd, "impervious": min(max(imp, 0.0), 100.0), "canopy": b["canopy"],
            "temp_f": b["temp_f"] + dtemp_f, "rain_summer_in": b["rain_summer_in"] * summer_ratio,
            "rain_winter_in": b["rain_winter_in"] * winter_ratio}


def ndvi(x: dict) -> float:
    """Mean summer NDVI over today's town for one year's weather (linear, revision of 2026-12-11)."""
    d = load()
    return d["ndvi0"] + sum(b * (x[k] - d["base_inputs"][k]) for k, b in growth_data()["weather"].items())


def growth_change(levers: dict) -> float:
    """Change in the greenness index from land built on or depaved, over the town and the land it grows onto."""
    g = growth_data()
    n, s = g["growth"], g["sprawl_open_share"]
    sprawl, medium, high, depaved = (levers.get(k, 0.0) for k in (
        "built_sprawl_acres", "built_medium_acres", "built_high_acres", "depaved_acres"))
    change = (sprawl * (s * n["open"] + (1 - s) * n["low"]) + medium * n["medium"] + high * n["high"]
              + depaved * (n["open"] - n["high"]))
    points = change / (load()["urban_area_acres"] + sprawl + medium + high)  # of plant cover
    return 100.0 * points / g["cover0"]


SUBURB_PER_ACRE, CORE_PER_ACRE = 7.5, 37.5  # the population scenarios' densities (P-1, P-2)


def with_growth_land(levers: dict, growth_max: float, mix: dict, population0: float) -> dict:
    """The scenario's levers plus the land business as usual's growth is built on (rule of 2026-12-21).

    growth_max is the largest population reached so far over 2020 to 2024, as a ratio, since land once
    built stays built; holding the population removes the growth and its land. mix is the demand model's
    suburb and core shares, as the mammal index places the same growth."""
    if levers.get("hold_population", 0):
        return levers
    n = max(population0 * (growth_max - 1.0), 0.0)
    out = dict(levers)
    out["built_sprawl_acres"] = levers.get("built_sprawl_acres", 0.0) + n * mix["suburb"] / SUBURB_PER_ACRE
    out["built_medium_acres"] = levers.get("built_medium_acres", 0.0) + n * mix["core"] / CORE_PER_ACRE
    return out


def built_land_change(levers: dict) -> float | None:
    """Plant cover on the land the scenario builds on or depaves, in percentage points of ground covered,
    against the desert or paving it replaced (Tucson's desert is 16.7 percent covered)."""
    g = growth_data()
    n, s = g["growth"], g["sprawl_open_share"]
    acres = {k: levers.get(k, 0.0) for k in ("built_sprawl_acres", "built_medium_acres", "built_high_acres", "depaved_acres")}
    if not any(acres.values()):
        return None
    change = (acres["built_sprawl_acres"] * (s * n["open"] + (1 - s) * n["low"]) + acres["built_medium_acres"] * n["medium"]
              + acres["built_high_acres"] * n["high"] + acres["depaved_acres"] * (n["open"] - n["high"]))
    return change / sum(acres.values())


def index(value: float) -> float:
    """Greenness as 100 times NDVI over its 2020 to 2024 mean."""
    return 100.0 * value / load()["ndvi0"]


@lru_cache(maxsize=1)
def golf() -> dict:
    return json.loads(GOLF_PATH.read_text())


def golf_change(levers: dict) -> float:
    """Change in the town's NDVI from retired golf courses (the shares retired together at most one)."""
    g = golf()
    desert, built = levers.get("golf_desert_share", 0.0), levers.get("golf_built_share", 0.0)
    total = desert + built
    if total > 1.0:
        desert, built = desert / total, built / total
    area = g["golf_acres"] / g["urban_area_acres"]
    return area * (desert * (g["desert_ndvi"] - g["golf_ndvi"]) + built * (g["built_ndvi"] - g["golf_ndvi"]))
