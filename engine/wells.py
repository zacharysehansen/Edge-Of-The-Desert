"""Wells at risk (ticket 13; methodology, "Wells at risk, fixed before building").

A registered well is at risk in a year when its depth to water reaches its
reported depth. Each well starts at the depth to water of its three nearest
measured wells over 2020 to 2024 and moves with its zone's simulated water
table. The well set is built by pipeline/wells_report.py.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("wells_data.json")


@lru_cache(maxsize=1)
def load() -> dict:
    d = json.loads(DATA.read_text())
    for w in d["wells"].values():
        w["depth_ft"] = np.asarray(w["depth_ft"], float)
        w["start_dtw_ft"] = np.asarray(w["start_dtw_ft"], float)
        w["from_year"] = np.array([-1 if y is None else y for y in w["from_year"]])
    return d


def at_risk(zone: str, years, zone_depth_ft, dtw_ref_ft: float) -> dict:
    """Number counted, number at risk and share at risk in each year.

    zone_depth_ft is the zone's depth to water in each year; the zone's rise
    since 2020 to 2024 is dtw_ref_ft minus it, and every well moves by that much.
    """
    w = load()["wells"][zone]
    years = np.asarray(years)
    shift = np.asarray(zone_depth_ft, float) - dtw_ref_ft
    dtw = w["start_dtw_ft"][None, :] + shift[:, None]
    exists = w["from_year"][None, :] <= years[:, None]
    risk = (dtw >= w["depth_ft"][None, :]) & exists
    n = exists.sum(axis=1)
    k = risk.sum(axis=1)
    return {"counted": n.tolist(), "at_risk": k.tolist(),
            "share": np.where(n > 0, k / np.maximum(n, 1), 0.0).tolist()}


def first_year_past(years, share, threshold: float) -> int | None:
    for y, s in zip(years, share):
        if s > threshold:
            return int(y)
    return None
