"""Runs outside the main table: the same entry point with an amount changed, in today's climate, with no water policy
and no pumping past the limit."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from models.choices import Amount, Combination


@dataclass(frozen=True)
class ExtraRun:
    name: str
    meaning: str
    values: Mapping[str, float]
    reaches: Callable[[Combination], bool]  # the combinations the change can reach

    def applies(self, c: Combination) -> bool:
        return c.policy == "none" and c.climate == "today" and c.wells == "today" and self.reaches(c)

    def change(self, amounts: Mapping[str, Amount]) -> dict[str, Amount]:
        """The amounts with this run's values, each a choice held at one value."""
        return {**amounts, **{n: replace(amounts[n], value=v, low=v, high=v) for n, v in self.values.items()}}


EXTRA_RUNS = (
    ExtraRun("lower use", "Water use per person falls evenly by a sixth to 2100, as in the city plan's second future",
             {"use_cut_by_2100": 1 / 6}, lambda c: True),
    ExtraRun("air cooled data centers", "Data centers use about 100 acre feet of recycled water a year, not 9,550",
             {"data_center_recycled": 100}, lambda c: c.economy == "E-1"),
    ExtraRun("P-4 without basins", "P-4 without its rain basins",
             {"basins_compact": 0}, lambda c: c.population == "P-4"),
    ExtraRun("E-3 and E-4 without basins", "E-3 and E-4 without their rain basins",
             {"basins_business": 0}, lambda c: c.economy in ("E-3", "E-4")),
)
