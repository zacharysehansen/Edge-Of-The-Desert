"""Feet of change in the water table near the city's wells, from how ADWR's Tucson model answers each flow.

ground_response.json holds the feet, year by year, after a lasting change of 10,000 acre feet a year in one flow, or of
20 percent in the recharge that follows rain. rule_tests/groundwater_response.py wrote it. A yearly series of changes
is the sum of lasting changes that start in different years.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from models.results import Case, wastewater

RESPONSE_FILE = Path(__file__).with_name("ground_response.json")
FLOWS = ("city wells", "Pima Mine Road", "golf", "farms", "downtown release", "wastewater near", "wastewater far",
         "Avra Valley wells", "rain recharge", "street basins")
YEARS = 75


@lru_cache
def load_response(path: Path = RESPONSE_FILE) -> np.ndarray:
    """Flow, year of the answer, year of the change. The answer to a change that came n years before."""
    feet = json.loads(path.read_text())["feet"]
    curves = np.array([feet.get(name, []) for name in FLOWS], float) if set(feet) == set(FLOWS) and all(
        len(v) == YEARS for v in feet.values()) else np.full((1, 1), np.nan)
    if not np.isfinite(curves).all():
        raise ValueError(f"the groundwater answers in {path} are incomplete or damaged")
    lag = np.arange(YEARS)[:, None] - np.arange(YEARS)
    return np.where(lag >= 0, curves[:, np.maximum(lag, 0)], 0.0)


def flows(cases: Sequence[Case], a: Mapping[str, float]) -> np.ndarray:
    """Year by flow, in the units of the response file. Each is more water in the ground."""
    near = a["wastewater_soaks_near"]
    rows = []
    for c in cases:
        w, river = c.near_wells, wastewater(replace(c, amounts=a))
        summer_share = a["summer_share_of_rain"]
        year_rain = (w.summer_rain * summer_share + w.winter_rain * (1 - summer_share)) / 100
        rain = (1 + year_rain) ** a["recharge_rain"] - 1
        rows.append((w.pumped_less, w.pima_mine_road, w.golf, w.farms, w.released, river * near, river * (1 - near),
                     -w.avra_pumped, rain / 0.2 * 10_000,
                     c.basin_acres * a["basin_soaking"] * (1 - a["basin_soaked_anyway"])))
    return np.array(rows) / 10_000


def with_levels(cases: Sequence[Case], a: dict[str, float]) -> list[Case]:
    """The same years with the well levels worked out from these amounts."""
    steps = np.diff(flows(cases, a), axis=0, prepend=0)
    feet = np.einsum("fts,sf->t", load_response(), steps) * a["ground_answer_size"]
    return [replace(c, level=float(f), amounts=a) for c, f in zip(cases, feet, strict=True)]
