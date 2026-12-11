"""The town's bird index, 2026 to 2100 (ticket 17).

Rules are in the methodology ("Birds, fixed before fitting"). The fitted model's
standard checklist prediction is averaged over Tucson's 2020 to 2024 checklist
locations. Each location's NDVI is its 2020 to 2024 value shifted by the town's
change in greenness, temperature by the climate run's change, and a location
within 500 m of the Santa Cruz counts as near water when its river mile lies
within the reach's miles flowing in June. The pipeline precomputes the sums on a
grid of NDVI shift and temperature change (pipeline/birds_report.py); this
module interpolates them. The index is 100 times the prediction over its value
at 2020 to 2024 inputs.

Data: ``birds_data.json``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).with_name("birds_data.json")
GROUPS = ("all", "riparian")


@lru_cache(maxsize=1)
def load() -> dict:
    d = json.loads(DATA_PATH.read_text())
    for g in GROUPS:
        d["groups"][g]["other"] = np.array(d["groups"][g]["other"])
        d["groups"][g]["bins"] = np.array(d["groups"][g]["bins"])
    d["dndvi"], d["dtemp"] = np.array(d["dndvi"]), np.array(d["dtemp"])
    return d


def _interp(grid: np.ndarray, dn: float, dt: float) -> np.ndarray:
    """Bilinear interpolation on the last two axes, clamped to the grid."""
    d = load()
    x, y = d["dndvi"], d["dtemp"]
    dn, dt = float(np.clip(dn, x[0], x[-1])), float(np.clip(dt, y[0], y[-1]))
    i = min(np.searchsorted(x, dn, side="right") - 1, len(x) - 2)
    j = min(np.searchsorted(y, dt, side="right") - 1, len(y) - 2)
    fx, fy = (dn - x[i]) / (x[i + 1] - x[i]), (dt - y[j]) / (y[j + 1] - y[j])
    return ((1 - fx) * (1 - fy) * grid[..., i, j] + fx * (1 - fy) * grid[..., i + 1, j]
            + (1 - fx) * fy * grid[..., i, j + 1] + fx * fy * grid[..., i + 1, j + 1])


def prediction(group: str, dndvi: float, dtemp_f: float, miles: dict) -> float:
    """Mean standard checklist prediction (species detected) over the town's locations."""
    d = load()
    g = d["groups"][group]
    total = float(_interp(g["other"], dndvi, dtemp_f))
    wet = np.array([b["mile"] <= miles[b["reach"]] for b in d["bins"]], dtype=int)
    if len(wet):
        binned = _interp(g["bins"], dndvi, dtemp_f)       # bins x water
        total += float(binned[np.arange(len(wet)), wet].sum())
    return total / d["n_locations"]


@lru_cache(maxsize=4)
def _base(group: str) -> float:
    return prediction(group, 0.0, 0.0, load()["today_miles"])


def index(group: str, dndvi: float, dtemp_f: float, miles: dict) -> float:
    return 100.0 * prediction(group, dndvi, dtemp_f, miles) / _base(group)


def paving_factor(points: float) -> float:
    """Share of native species left when *points* percent more of the ground is paved (pipeline/birds_paving.py)."""
    from engine.greenness import growth_data
    return float(np.exp(growth_data()["birds_per_10_points_paved"] * points / 10.0))
