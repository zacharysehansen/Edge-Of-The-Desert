"""Flowing river, riverside condition and native fish habitat, 2026 to 2100 (ticket 16).

Rules are in the methodology ("River and native fish, fixed before building").
Each reach's miles flowing in mid June are its 2020 to 2024 mean times the
ratio of water released into it to its 2020 to 2024 mean, never more than the
reach's length. The northwest reach's release grows with the town's
population; the Heritage reach's release holds unless W-2 adds to it. Miles
flowing in June are classed wet; the rest of each reach takes its gage's
2020 to 2024 flow permanence class. Fish habitat equals miles flowing in June.

Data: ``river_data.json`` (pipeline/river_report.py).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).with_name("river_data.json")
REACHES = ("heritage", "northwest")


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(DATA_PATH.read_text())


def _miles(r: dict, release_af: float) -> float:
    return min(r["length_miles"], r["miles0"] * max(release_af, 0.0) / r["release0_af"])


def town(people_ratio: float, heritage_added_af: float = 0.0, summer_rain_ratio: float = 1.0,
         taken_af: float = 0.0) -> dict:
    """Releases, miles flowing in June, condition miles and the change in river zone recharge.

    taken_af is effluent piped to industry from the northwest plants before it reaches the river."""
    d = load()
    rel = {"northwest": max(d["reaches"]["northwest"]["release0_af"] * people_ratio ** d["people_elasticity"] - taken_af, 0.0),
           "heritage": d["reaches"]["heritage"]["release0_af"] + heritage_added_af}
    flowing = {k: _miles(d["reaches"][k], rel[k]) for k in REACHES}
    cls = {"wet": 0.0, "intermediate": 0.0, "dry": 0.0}
    for k in REACHES:
        cls["wet"] += flowing[k]
        cls[d["rest_class"][k]] += d["reaches"][k]["length_miles"] - flowing[k]
    miles = sum(flowing.values())
    recharge = (d["recharge_per_af_cortaro"] * (rel["northwest"] - d["reaches"]["northwest"]["release0_af"])
                + heritage_added_af)
    st = d["storm"]
    storm = st["flow0_af"] * summer_rain_ratio ** st["b"]
    return {"flow_af": sum(rel.values()) + storm, "storm_af": storm, "release_af": rel, "reach_miles": flowing, "miles": miles, "fish_miles": miles,
            "condition_miles": cls, "recharge_change_af": recharge}
