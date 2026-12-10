"""The town's urban greenness, 2026 to 2100 (ticket 14).

Rules are in the methodology ("Greenness, fixed before fitting"). Each year's
inputs are Tucson's 2020 to 2024 means changed by the scenario and the climate
run: water use per person from the demand model (with harvested rain added
back), the impervious share raised by the scenario's paved acres over the
urban area, tree canopy held, temperature shifted and both rains scaled by the
run's change against its 2013 to 2032 mean. The model's change from its value
at the 2020 to 2024 inputs is added to the observed 2020 to 2024 NDVI, so fit
error at today's inputs does not move the line.

Retired golf courses change the town's NDVI directly (methodology, "Golf
courses, fixed before building"): the retired share of the golf area takes the
NDVI of desert scrub or of developed land in place of golf turf.

Data: ``greenness_data.json`` (pipeline/greenness_report.py) and
``golf_data.json`` (pipeline/golf_report.py).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from engine import gbm

DATA_PATH = Path(__file__).with_name("greenness_data.json")
GOLF_PATH = Path(__file__).with_name("golf_data.json")


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(DATA_PATH.read_text())


@lru_cache(maxsize=1)
def _base_prediction() -> float:
    d = load()
    return gbm.predict(d["model"], d["base_inputs"])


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
    """Mean summer NDVI over the town for one year's inputs."""
    d = load()
    return d["ndvi0"] + gbm.predict(d["model"], x) - _base_prediction()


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
