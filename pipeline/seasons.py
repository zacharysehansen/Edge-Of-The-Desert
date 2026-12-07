"""The fixed split of each model year into winter and summer, used everywhere.

Model year Y runs from November of Y-1 to October of Y.
- winter of Y: November and December of Y-1, January to April of Y. The cool
  season of Pacific frontal storms, which give long, gentle flows in the
  washes and most of the recharge from mountain fronts and channels.
- summer of Y: May to October of Y, the hot dry foresummer and the monsoon.
Pumping, recharge and population records are calendar year totals, and are
used as the model year with the same number, two months later.
"""

from __future__ import annotations

import numpy as np

WINTER_MONTHS = (11, 12, 1, 2, 3, 4)
SUMMER_MONTHS = (5, 6, 7, 8, 9, 10)


def model_year(year, month):
    """Model year of a calendar month (November and December go to next year)."""
    year, month = np.asarray(year), np.asarray(month)
    return year + (month >= 11)


def season(month):
    """'winter' or 'summer' for each calendar month."""
    return np.where(np.isin(np.asarray(month), WINTER_MONTHS), "winter", "summer")
