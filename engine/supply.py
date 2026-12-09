"""Supply rule and recharge credits ledger (ticket 10).

The rule (methodology, "CAP shortage, fixed before building"):

- CAP water delivered to the town each year is its allocation less the
  shortage that the Final EIS allocation model gives at the Lower Basin
  shortage of the year's Colorado River flow class (``supply_data.json``,
  written by pipeline/supply_report.py).
- All CAP water delivered is recharged in the recharge zone. The town uses it
  first, up to demand, by recovering it there; reclaimed water comes second;
  groundwater pumped in the town meets the rest.
- CAP water delivered and not used in the same year earns credits less the
  cut to the aquifer. Groundwater beyond CAP and reclaimed water draws credits
  down first; the balance never falls below zero.
- The ledger is paper only: nothing it holds changes a physical term, so it
  never changes a water level.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).with_name("supply_data.json")
FUTURES = ("dry", "middle", "wet")


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(DATA_PATH.read_text())


def flow_class(future: str, drought: bool, year: int, data: dict | None = None) -> str:
    d = data or load()
    if future not in d["future_class"]:
        raise ValueError(f"unknown climate future {future!r}")
    y0, y1 = d["drought_years"]
    return d["drought_class"] if drought and y0 <= year <= y1 else d["future_class"][future]


def town_shortage(lower_basin_maf: float, data: dict | None = None) -> float:
    t = (data or load())["town_shortage_table"]
    return float(np.interp(lower_basin_maf, t["lower_basin_shortage_maf"], t["town_shortage_af"]))


def cap_delivery(future: str, drought: bool, year: int, data: dict | None = None) -> float:
    """Acre feet of CAP water delivered to the town in a year."""
    d = data or load()
    lb = d["lower_basin_shortage_maf"][flow_class(future, drought, year, d)]
    return max(d["allocation_af"] - town_shortage(lb, d), 0.0)


@dataclass(frozen=True)
class Supply:
    """One year's physical supply, in acre feet."""
    demand: float
    cap_delivered: float      # recharged in the recharge zone
    cap_used: float           # recovered in the recharge zone
    reclaimed_used: float
    groundwater: float        # pumped in the town

    @property
    def cap_stored(self) -> float:
        return self.cap_delivered - self.cap_used


def allocate(demand: float, cap_delivered: float, reclaimed_available: float) -> Supply:
    """CAP first, reclaimed water second, groundwater for the rest."""
    if min(demand, cap_delivered, reclaimed_available) < 0:
        raise ValueError("demand and supplies must not be negative")
    cap_used = min(demand, cap_delivered)
    reclaimed_used = min(demand - cap_used, reclaimed_available)
    return Supply(demand, cap_delivered, cap_used, reclaimed_used, demand - cap_used - reclaimed_used)


@dataclass
class Ledger:
    """Recharge credits on paper. Holds no physical water."""
    balance: float = 0.0
    cut_to_aquifer: float | None = None

    def step(self, s: Supply) -> dict:
        cut = load()["cut_to_aquifer"] if self.cut_to_aquifer is None else self.cut_to_aquifer
        earned = s.cap_stored * (1 - cut)
        self.balance += earned
        recovered = min(self.balance, s.groundwater)
        self.balance -= recovered
        return {"credits_earned": earned, "credits_recovered": recovered,
                "groundwater_without_credits": s.groundwater - recovered,
                "credit_balance": self.balance}


def run(demand: dict[int, float], reclaimed: dict[int, float], future: str, drought: bool,
        start_balance: float = 0.0) -> list[dict]:
    """Supply and ledger year by year. Physical terms never depend on the ledger."""
    ledger = Ledger(balance=start_balance)
    out = []
    for year in sorted(demand):
        s = allocate(demand[year], cap_delivery(future, drought, year), reclaimed.get(year, 0.0))
        out.append({"year": year, "demand": s.demand, "cap_delivered": s.cap_delivered,
                    "cap_used": s.cap_used, "cap_stored": s.cap_stored,
                    "reclaimed_used": s.reclaimed_used, "groundwater": s.groundwater}
                   | ledger.step(s))
    return out
