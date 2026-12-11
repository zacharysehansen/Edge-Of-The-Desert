"""The town's desert mammal index, 2026 to 2100 (ticket 18).

A declared relationship, not a fitted model. Rules are in the methodology
("Desert mammals, fixed before building"). Native mammal species at a wash
camera fall by 0.07 for each percentage point of impervious surface nearby
(Burnett 2025, 62 cameras on Tucson's washes, 2021 to 2022). The index is the
species count at the town's impervious share, as 100 times its value at the
2020 to 2024 share. Paving comes from the scenario's paving lever plus the
growth of business as usual paved at the population scenarios' rates.

Data: ``mammals_data.json`` (pipeline/mammals_report.py).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).with_name("mammals_data.json")


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(DATA_PATH.read_text())


def species(impervious_pct: float) -> float:
    """Native mammal species at a wash camera in the channel, at the study's mean effort, no people."""
    c = load()["coef"]
    imp = min(max(impervious_pct, 0.0), 100.0)
    return max(c["intercept"] + c["effort"] * c["mean_effort_nights"] + c["impervious"] * imp, 0.0)


def acres_paved(levers: dict, growth: float) -> float:
    """Acres paved against 2020 to 2024: the scenario's paving lever plus business as usual growth."""
    d = load()
    added = 0.0
    if not levers.get("hold_population", 0):
        n = d["population0"] * (growth - 1.0)
        added = sum(n * d["mix"][k] * d["paved_per_person"][k] for k in d["mix"])
    return levers.get("impervious_acres", 0.0) + added


def impervious(acres: float) -> float:
    d = load()
    return d["impervious0"] + 100.0 * acres / d["urban_area_acres"]


def index_at(impervious_pct: float) -> float:
    return 100.0 * species(impervious_pct) / species(load()["impervious0"])


def index(levers: dict, growth: float) -> float:
    """The mammal index (today = 100) for one year's levers and the business as usual growth factor."""
    return index_at(impervious(acres_paved(levers, growth)))
