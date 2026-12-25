"""The choices a combination can hold, and every amount the models use."""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

AMOUNTS_FILE = Path(__file__).with_name("amounts.toml")
RAIN_PATH_FILE = Path(__file__).with_name("rain_path.json")
LARGE_FIRES_FILE = Path(__file__).with_name("large_fires.json")
KINDS = ("measured", "assumed", "choice")

POPULATION = {
    "today": "Today's town, nothing changed",
    "none": "Ordinary growth, 185,000 more people",
    "P-1": "500,000 more people, spread out",
    "P-2": "500,000 more people, compact",
    "P-3": "500,000 more people, compact with rain basins",
    "P-4": "250,000 more people, compact with rain basins",
    "P-5": "Growth stops",
}
ECONOMY = {
    "none": "No economy choice",
    "E-1": "Two large data centers",
    "E-2": "Ordinary business growth",
    "E-3": "Water efficient business growth",
    "E-4": "Farms and golf become low water industry",
    "E-5": "Farms and golf become open space",
}
POLICY = {
    "none": "No water policy",
    "W-1": "Store half the river water and pump groundwater",
    "W-2": "Release more recycled water downtown",
    "W-3": "Cap city groundwater pumping at today's level",
    "W-4": "Raise the price of water by half",
    "W-5": "Rain basins on all of today's streets",
}
CLIMATE = {
    "today": "Today's climate",
    "wetter": "Wetter",
    "dry": "Dry",
}
RIVER = {
    "144": "Cuts end after 2028: 144,000 acre feet of Colorado River water a year",
    "124": "Cuts stay as they are: 124,000 acre feet a year",
    "72": "Large cut: 72,000 acre feet a year from 2029",
    "22": "Severe cut: 22,000 acre feet a year from 2029",
}
WELLS = {
    "today": "Today's wells, inside the legal limit",
    "valley": "New wells across Avra Valley, past the legal limit",
}


class AmountError(ValueError):
    """An amount is missing, malformed or has no source."""


@dataclass(frozen=True)
class Amount:
    name: str
    value: float
    low: float
    high: float
    unit: str
    source: str
    kind: str
    high_eases: bool = False


@dataclass(frozen=True)
class Combination:
    population: str
    economy: str
    policy: str
    climate: str
    river: str = "144"
    wells: str = "today"

    def __post_init__(self):
        for choice, known in zip(self.codes, (POPULATION, ECONOMY, POLICY, CLIMATE, RIVER, WELLS), strict=True):
            if choice not in known:
                raise ValueError(f"unknown choice {choice!r}, expected one of {', '.join(known)}")

    @property
    def codes(self) -> tuple[str, ...]:
        return self.population, self.economy, self.policy, self.climate, self.river, self.wells

    @property
    def id(self) -> str:
        return "/".join(self.codes)

    @property
    def names(self) -> tuple[str, ...]:
        return (POPULATION[self.population], ECONOMY[self.economy],
                POLICY[self.policy], CLIMATE[self.climate], RIVER[self.river], WELLS[self.wells])


def load_amounts(path: Path = AMOUNTS_FILE) -> dict[str, Amount]:
    """Read the amounts file. Anything missing or out of order stops here."""
    amounts = {}
    for name, row in tomllib.loads(Path(path).read_text()).items():
        for field in ("value", "unit", "source", "kind"):
            if row.get(field) in (None, ""):
                raise AmountError(f"{name}: {field} is missing")
        unknown = set(row) - {f.name for f in fields(Amount)}
        if unknown:
            raise AmountError(f"{name}: unknown field {', '.join(sorted(unknown))}")
        row = {"low": row["value"], "high": row["value"], **row}
        for field in ("value", "low", "high"):
            number = row[field]
            if isinstance(number, bool) or not isinstance(number, int | float) or not math.isfinite(number):
                raise AmountError(f"{name}: {field} is not a number: {number!r}")
        if not isinstance(row.get("high_eases", False), bool):
            raise AmountError(f"{name}: high_eases must be true or false")
        amount = Amount(name=name, **row)
        if not amount.low <= amount.value <= amount.high:
            raise AmountError(f"{name}: low, value and high are out of order")
        if amount.kind not in KINDS:
            raise AmountError(f"{name}: kind must be one of {', '.join(KINDS)}")
        if amount.kind == "assumed" and amount.low == amount.high:
            raise AmountError(f"{name}: an assumed amount needs a range")
        amounts[name] = amount
    if not amounts:
        raise AmountError(f"{path} holds no amounts")
    return amounts


@lru_cache
def load_rain_path(path: Path = RAIN_PATH_FILE) -> dict[str, dict[str, tuple[float, ...]]]:
    """Rain by year in each climate, 2026 on, as percent change. Written by rule_tests/rain_path.py."""
    paths = {climate: {season: tuple(v) for season, v in seasons.items()}
             for climate, seasons in json.loads(path.read_text())["path"].items()}
    values = [v for seasons in paths.values() for v in seasons.values()]
    if set(paths) != set(CLIMATE) - {"today"} or any(len(v) != 61 or not all(map(math.isfinite, v)) for v in values):
        raise AmountError(f"{path} is incomplete or damaged")
    return paths


@lru_cache
def load_large_fires(path: Path = LARGE_FIRES_FILE) -> dict[str, tuple[tuple[float, float, float], ...]]:
    """Large fires by year in each climate, 2026 on, as percent change. Written by rule_tests/large_fires.py."""
    paths = {climate: tuple(zip(*(ends[e] for e in ("low", "middle", "high")), strict=True))
             for climate, ends in json.loads(path.read_text())["path"].items()}
    if set(paths) != set(CLIMATE) - {"today"} or any(
            len(p) != 61 or not all(low <= middle <= high < math.inf for low, middle, high in p) for p in paths.values()):
        raise AmountError(f"{path} is incomplete or damaged")
    return paths


@dataclass(frozen=True)
class Plan:
    """What a combination adds up to: only amounts, so no rule can see its name."""

    # Reached evenly by 2100
    people_added: float = 0
    homes_acres: float = 0
    basin_acres: float = 0
    green_space_acres: float = 0  # pavement turned into desert plants
    # Reached evenly over years_to_arrive
    business_acres: float = 0
    business_drinking_water: float = 0
    data_center_recycled: float = 0
    farm_acres_retired: float = 0
    farm_acres_built: float = 0
    golf_groundwater_retired: float = 0
    golf_acres_retired: float = 0
    golf_acres_built: float = 0
    business_basin_acres: float = 0
    business_greenness: float = 0  # change against the desert it replaces
    price_cut: float = 0
    # From the first year
    new_home_use: float = 0
    new_home_paving: float = 0  # percent
    new_home_greenness: float = 0  # change against the desert it replaces
    downtown_release_added: float = 0
    river_share_first: float = 1
    groundwater_limit: float = 0
    city_wells_limit: float = 0  # 0: the city wells pump their usual amount and Avra Valley the rest
    cap_holds: bool = False  # a promise not to pump more, kept even when the town is short
    river_from_2029: float = 0
    new_wells: bool = False  # over all of Avra Valley, pumping past the legal limit
    # Climate
    summer_rain: float = 0
    winter_rain: float = 0
    drought: bool = False
    summer_path: tuple[float, ...] = ()  # percent change by year from the climate models
    winter_path: tuple[float, ...] = ()
    large_fires_path: tuple[tuple[float, float, float], ...] = ()  # low, middle and high percent change by year


def plan(c: Combination, a: dict[str, float]) -> Plan:
    """Turn the six choices into amounts and add them up."""
    parts: dict[str, Any] = {
        "groundwater_limit": a["city_groundwater_limit"],
        "business_greenness": a["green_building_business"],
    }

    def homes(people: str, kind: str, basins: bool = False) -> dict[str, Any]:
        thousands = a[people] / 1000
        return {"people_added": a[people],
                "homes_acres": thousands * a[f"acres_{kind}"],
                "new_home_use": a[f"new_home_use_{kind}"],
                "new_home_paving": a[f"paving_{kind}"],
                "new_home_greenness": a[f"green_building_{kind}"],
                "basin_acres": thousands * a["basins_compact"] if basins else 0}

    def business(use: str) -> dict[str, float]:
        return {"business_acres": a["business_acres"],
                "business_drinking_water": a["business_acres"] * a[use]}

    retired = {"farm_acres_retired": a["farm_acres_retired"],
               "golf_groundwater_retired": a["golf_groundwater_retired"],
               "golf_acres_retired": a["golf_acres"]}

    paths, fires = load_rain_path(), load_large_fires()

    def climate(name: str, drought: bool = False) -> dict[str, Any]:
        return {"summer_rain": a[f"summer_rain_{name}"],
                "winter_rain": a[f"winter_rain_{name}"],
                "summer_path": paths[name]["summer"],
                "winter_path": paths[name]["winter"],
                "large_fires_path": fires[name],
                "drought": drought}

    population: dict[str, dict[str, Any]] = {
        "today": {},
        "none": homes("people_ordinary_growth", "spread_out"),
        "P-1": homes("people_large_growth", "spread_out"),
        "P-2": homes("people_large_growth", "compact"),
        "P-3": homes("people_large_growth", "compact", basins=True),
        "P-4": homes("people_small_growth", "compact", basins=True),
        "P-5": {"green_space_acres": a["green_space_acres"]},
    }
    economy = {
        "none": {},
        "E-1": {"business_acres": a["data_center_acres"],
                "data_center_recycled": a["data_center_recycled"]},
        "E-2": business("ordinary_business_use"),
        "E-3": {**business("efficient_business_use"),
                "business_basin_acres": a["business_acres"] * a["basins_business"]},
        "E-4": {**retired, "farm_acres_built": a["farm_acres_retired"], "golf_acres_built": a["golf_acres"],
                "business_basin_acres": (a["farm_acres_retired"] + a["golf_acres"]) * a["basins_business"],
                "business_drinking_water": a["low_water_industry_use"]},
        "E-5": retired,
    }
    policy = {
        "none": {},
        "W-1": {"river_share_first": a["river_share_first"],
                "city_wells_limit": a["city_wells_most"]},
        "W-2": {"downtown_release_added":
                a["downtown_release_permit"] - a["downtown_release_today"]},
        "W-3": {"groundwater_limit": a["city_groundwater_today"], "cap_holds": True},
        "W-4": {"price_cut": a["price_cut_in_home_use"]},
        "W-5": {"basin_acres": a["basins_todays_streets"]},
    }
    climates = {
        "today": {},
        "wetter": climate("wetter"),
        "dry": climate("dry", drought=True),
    }
    river = {"river_from_2029": a["river_right"] if c.river == "144" else a[f"cap_{c.river}"]}
    wells = {"new_wells": c.wells == "valley"}
    basins = 0.0
    taken: set[str] = set()
    for chosen in (population[c.population], economy[c.economy], policy[c.policy], climates[c.climate], river, wells):
        basins += chosen.get("basin_acres", 0)
        clash = taken & chosen.keys()
        if clash:
            raise ValueError(f"{c.id}: two choices both set {', '.join(sorted(clash))}")
        taken |= chosen.keys() - {"basin_acres"}
        parts |= chosen
    return Plan(**{**parts, "basin_acres": basins})
