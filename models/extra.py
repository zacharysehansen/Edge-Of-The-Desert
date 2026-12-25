"""Runs outside the 864: the same entry point with an amount or two changed."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from models.choices import Amount, Combination


@dataclass(frozen=True)
class ExtraRun:
    name: str
    meaning: str
    values: Mapping[str, float]
    applies: Callable[[Combination], bool]  # the combinations the change can reach

    def change(self, amounts: Mapping[str, Amount]) -> dict[str, Amount]:
        """The amounts with this run's values, each held at one value in all three cases."""
        return {**amounts, **{n: replace(amounts[n], value=v, low=v, high=v) for n, v in self.values.items()}}


EXTRA_RUNS = (
    ExtraRun("without new green space", "P-5 without its new green space. With no other choice, today's town held fixed",
             {"green_space_acres": 0}, lambda c: c.population == "P-5"),
    ExtraRun("lower use", "Water use per person falls evenly by a sixth to 2100, as in the city plan's second future",
             {"use_cut_by_2100": 1 / 6}, lambda c: True),
    ExtraRun("compact homes at 58 gallons", "New compact homes use 58 gallons per person per day, not 73",
             {"new_home_use_compact": 58}, lambda c: c.population in ("P-2", "P-3", "P-4")),
    ExtraRun("air cooled data centers", "Data centers use about 100 acre feet of recycled water a year, not 9,550",
             {"data_center_recycled": 100}, lambda c: c.economy == "E-1"),
    ExtraRun("P-4 without basins", "P-4 without its rain basins",
             {"basins_compact": 0}, lambda c: c.population == "P-4"),
    ExtraRun("E-3 and E-4 without basins", "E-3 and E-4 without their rain basins",
             {"basins_business": 0}, lambda c: c.economy in ("E-3", "E-4")),
    ExtraRun("worst river case", "The dry climate with 22,000 acre feet of river water a year from 2029, not 72,000",
             {"river_dry": 22_000}, lambda c: c.climate == "dry"),
)
