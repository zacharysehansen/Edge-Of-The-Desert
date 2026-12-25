"""How much of a change in pumping or recharge elsewhere reaches the ground near the city's own wells?

Uses the Theis equation at the spreading speed of the state model's ground (median within 4 miles of city wells).
The answer is a share: 1 is as strong as pumping at the city wells themselves. City wells count by what they pumped.
    python -m rule_tests.reach_of_recharge
"""

import numpy as np
import pandas as pd

from rule_tests.groundwater_rerun import adwr_wells, cell

SPEED = 1.25e7  # square feet a year
PIMA_MINE_ROAD = (-110.9575, 32.013)
DOWNTOWN_RELEASE = (-110.985, 32.212)
YEARS = (10, 25, 74)


def well_function(u: np.ndarray) -> np.ndarray:
    """Abramowitz and Stegun 5.1.53 and 5.1.56."""
    near = (-np.log(u) - .57721566 + .99999193 * u - .24991055 * u**2 + .05519968 * u**3 - .00976004 * u**4
            + .00107857 * u**5)
    top = u**4 + 8.5733287401 * u**3 + 18.059016973 * u**2 + 8.6347608925 * u + .2677737343
    bottom = u**4 + 9.5733223454 * u**3 + 25.6329561486 * u**2 + 21.0996530827 * u + 3.9584969228
    return np.where(u <= 1, near, np.exp(-np.minimum(u, 700)) / u * top / bottom)


def main() -> None:
    city = pd.read_csv("data/areas/city_groundwater_wells.csv")
    weight = (city.pumped_af_since_2007 / city.pumped_af_since_2007.sum()).to_numpy()
    row, column = (np.asarray(v) for v in cell(city.lon, city.lat))
    golf = adwr_wells()
    golf = golf[(golf.tag == "TF") & (golf.af > 0)]
    if city.isna().any().any() or golf.empty:
        raise ValueError("wells are missing")
    mine_row, mine_column = (np.asarray(v) for v in cell([PIMA_MINE_ROAD[0]], [PIMA_MINE_ROAD[1]]))
    town_row, town_column = (np.asarray(v) for v in cell([DOWNTOWN_RELEASE[0]], [DOWNTOWN_RELEASE[1]]))
    sources = {"city wells": (row, column, weight), "Pima Mine Road": (mine_row, mine_column, np.ones(1)),
               "downtown release": (town_row, town_column, np.ones(1)),
               "golf and other turf": (golf.r.to_numpy(), golf.c.to_numpy(), (golf.af / golf.af.sum()).to_numpy())}
    print("turf wells", len(golf), "pumping", round(golf.af.sum()), "acre feet in 2010")

    def effect(name: str, years: int) -> float:
        r, c, share = sources[name]
        feet = np.maximum(np.hypot(row[:, None] - r, column[:, None] - c), 0.5) * 2640
        return float(weight @ well_function(feet**2 / (4 * SPEED * years)) @ share)

    for name in list(sources)[1:]:
        print(name, {y: round(effect(name, y) / effect("city wells", y), 3) for y in YEARS}, "by years since the change")


if __name__ == "__main__":
    main()
