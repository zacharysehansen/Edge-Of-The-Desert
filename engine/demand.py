"""The town's municipal demand, 2026 to 2100 (ticket 12).

Rules are in the methodology ("Demand, fixed before fitting"). Use per person
is a business and lost water part plus a residential part that depends on
density class (core or suburb). Temperature, rain and price change the whole
of it by a percentage, and it never falls below the business part plus an
indoor floor. The town's demand is its 2020 to 2024 demand times the ratio of
this year's people times use per person to that of 2020 to 2024.

Data: ``demand_data.json`` (pipeline/demand_report.py).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).with_name("demand_data.json")
CLASSES = ("core", "suburb")


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(DATA_PATH.read_text())


def climate(future: str, drought: bool, run_id: str) -> dict:
    """Temperature (F) and rain (inches) changes from 2013 to 2032 for one climate run."""
    return load()["climate"][f"{future}|{'on' if drought else 'off'}"][run_id]


def factor(dtemp_f: float, drain_in: float, price_change: float) -> float:
    """Multiplier on use per person for a temperature and rain change and a real price change."""
    d = load()
    if price_change <= -1:
        raise ValueError("a price change must leave a positive price")
    return math.exp(d["temp_per_f"] * dtemp_f + d["rain_per_in"] * drain_in) * (1 + price_change) ** d["price_elasticity"]


def town(year: int, levers: dict, dtemp_f: float = 0.0, drain_in: float = 0.0) -> dict:
    """People, use per person and demand as a multiple of 2020 to 2024, for one year."""
    d = load()
    i = year - d["start"]
    if not 0 <= i < len(d["growth"]):
        raise ValueError(f"{year} is outside {d['start']} to {d['years'][-1]}")
    g = 1.0 if levers.get("hold_population", 0) else d["growth"][i]
    n0 = d["population0"]
    added = {k: levers.get(f"population_{k}", 0.0) for k in CLASSES}
    people = {k: n0 * g * d["mix"][k] + added[k] for k in CLASSES}
    if min(people.values()) < 0:
        raise ValueError("a class cannot have fewer than zero people")
    per = {k: d["business_gpcd"] + d["res_gpcd"][k] for k in CLASSES}
    gallons = sum(people[k] * per[k] for k in CLASSES)
    # green stormwater infrastructure replaces part of the outdoor use of the residents it serves:
    # gsi_outdoor_share for added residents, gsi_existing_share for those of 2020 to 2024 (W-5)
    outdoor = {k: d["res_gpcd"][k] - d["floor_gpcd"] for k in CLASSES}
    gsi_new, gsi_old = levers.get("gsi_outdoor_share", 0.0), levers.get("gsi_existing_share", 0.0)
    harvested = sum((gsi_new * added[k] + gsi_old * n0 * d["mix"][k]) * outdoor[k] for k in CLASSES)
    gallons -= harvested
    total = sum(people.values())
    f = factor(dtemp_f, drain_in, levers.get("price_change", 0.0))
    gallons = max(gallons * f, total * (d["business_gpcd"] + d["floor_gpcd"]))
    # harvested rain still waters landscape, so greenness sees it as water use (methodology, Greenness)
    return {"people": total, "gpcd": gallons / total, "ratio": gallons / (n0 * d["gpcd0"]),
            "green_gpcd": (gallons + harvested * f) / total, "suburb": people["suburb"]}
