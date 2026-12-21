"""The town's wildfire risk, 2026 to 2100 (ticket 15).

Rules are in the results ("Wildfire in the town, fixed before building"),
from the model frozen before the sealed final check. Each of Tucson's 2 km
cells burns at a rate per km2 for each kind of land; scrub and grass are
scaled by the winter rain ratio to one fitted power and other land to a
second; housing next to wildland and other housing scale the cell. The town's
expected fires of at least 10 acres a year are Tucson's 2020 to 2024 mean times
one plus half the model's change from Tucson's 2020 to 2024 inputs. Housing
next to wildland grows with the town's suburban residents; buffelgrass spread
since 2019 turns shrub and scrub into grassland fuel. The class is 1 (low),
2 (medium) or 3 (high) against the thirds of Tucson's expected fires in 1992
to 2024.

In the scenarios housing is held at today's (2026-12-11): the effect of new homes
failed its test on sealed cities, so only winter rain and buffelgrass move the risk.

Data: ``fire_data.json`` (pipeline/fire_engine_report.py).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).with_name("fire_data.json")
LAND = ["developed", "developed_open", "barren", "forest", "shrub", "grass", "crops", "wetland"]
FINE = ("shrub", "grass")


@lru_cache(maxsize=1)
def load() -> dict:
    d = json.loads(DATA_PATH.read_text())
    c = d["cells"]
    d["_km2"] = np.array(c["km2"])
    d["_land"] = {k: np.array(c[k]) * d["_km2"] for k in LAND}  # km2 of each land type per cell
    d["_wui"] = np.array(c["wui"])
    d["_other"] = np.array(c["other"])
    d["_shrub_total"] = float(d["_land"]["shrub"].sum())
    return d


LARGE_PATH = Path(__file__).with_name("fire_large_data.json")


@lru_cache(maxsize=1)
def load_large() -> dict:
    """Large fires (MTBS, 1,000 acres or more, within 100 km), season and heat (ticket 26, passed 2011 to 2024)."""
    return json.loads(LARGE_PATH.read_text())


def large(future: str) -> dict:
    """Expected large fires a year in a climate future: median and 10th to 90th percentile over its runs.
    Driven by temperature alone, so the drought switch and the scenarios do not change it."""
    d = load_large()
    e = np.array([d["runs"][r]["expected"] for r in d["futures"][future]])
    y = np.array(d["years"])
    late, first = y >= 2071, y <= 2035
    return {"years": d["years"], "median": np.median(e, axis=0).round(3).tolist(),
            "band_low": np.percentile(e, 10, axis=0).round(3).tolist(),
            "band_high": np.percentile(e, 90, axis=0).round(3).tolist(),
            "mean_2026_2035": float(e[:, first].mean()), "mean_2071_2100": float(e[:, late].mean()),
            "observed_1984_2010": d["observed_mean_1984_2010"], "observed_2011_2024": d["observed_mean_2011_2024"],
            "note": "Fires of 1,000 acres or more within 100 km of Tucson, mostly in the mountains. They follow the "
                    "season and each month's heat: about 28% more for each degree C a month runs hot (tested on "
                    "2011 to 2024). Late century heat is beyond anything in the 1984 to 2024 record."}


def buffel_km2(year: float) -> float:
    b = load()["buffel"]
    return b["km2_2018"] * (1 + b["rate"]) ** (min(year, b["hold_after"]) - b["start"])


def inputs_for(year: float, wui_scale: float = 1.0, rain_mm: float | None = None) -> dict:
    d = load()
    return {"year": year, "wui_scale": wui_scale, "rain_mm": d["rain0_mm"] if rain_mm is None else rain_mm}


def _model(x: dict) -> float:
    d = load()
    lr = math.log(x["rain_mm"] / d["rain_mean_mm"])
    # buffelgrass spread since the land cover year turns shrub and scrub into grassland fuel
    f = (buffel_km2(x["year"]) - buffel_km2(d["buffel"]["land_year"])) / d["_shrub_total"]
    land = dict(d["_land"])
    land["grass"] = d["_land"]["grass"] + f * d["_land"]["shrub"]
    land["shrub"] = d["_land"]["shrub"] * (1 - f)
    r = d["rates"]
    fine = sum(r[k] * land[k] for k in FINE) * math.exp(d["rain"]["fine"] * lr)
    other = sum(r[k] * land[k] for k in LAND if k not in FINE) * math.exp(d["rain"]["other"] * lr)
    km2 = d["_km2"]
    people = np.exp(d["beta"]["log_wui"] * np.log1p(d["_wui"] * x["wui_scale"] / km2)
                    + d["beta"]["log_other"] * np.log1p(d["_other"] / km2))
    return float(np.sum((fine + other) * people))


@lru_cache(maxsize=1)
def _model0() -> float:
    return float(np.mean([_model(inputs_for(y)) for y in range(2020, 2025)]))


def expected_from(x: dict) -> float:
    d = load()
    return d["fires0"] * (1 + d["shrink"] * (_model(x) / _model0() - 1))


def expected(year: int, suburb_people: float, winter_ratio: float = 1.0) -> float:
    """Expected fires of at least 10 acres in the town's fire area in one year."""
    d = load()
    return expected_from(inputs_for(year, suburb_people / d["suburb0"], d["rain0_mm"] * winter_ratio))


def risk_class(fires: float) -> int:
    lo, hi = load()["cuts"]
    return 1 if fires < lo else (2 if fires < hi else 3)
