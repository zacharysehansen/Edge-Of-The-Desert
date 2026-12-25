"""How much of the water a street basin catches gets past the plants' roots? A daily water balance, not a measurement.

Airport rain and temperature, 1985 to 2024. The inputs were fixed in DESIGN_NOTES.md before the run.
    python -m rule_tests.basin_soaking
"""

import numpy as np
import pandas as pd

STREET_PER_BASIN = 36_349 / 3_400
HELD_MM, LOST_MM, RUNOFF = 203.0, 2.0, 0.85  # 8 inches of ponding, first wetting of the street, share that runs off
CASES = {"low": (360.0, 1.0), "middle": (240.0, 0.75), "high": (120.0, 0.5)}  # soil water held by roots (mm), plant use


def weather() -> pd.DataFrame:
    d = pd.read_csv("data/raw/v5/ghcn_USW00023160_daily.csv", low_memory=False)
    d["day"] = pd.to_datetime(d.DATE)
    d = d[d.day.between("1985-01-01", "2024-12-31")].set_index("day")[["PRCP", "TMAX", "TMIN"]]
    if len(d) != 14_610 or d.index.duplicated().any() or d.PRCP.isna().any() or d[["TMAX", "TMIN"]].isna().sum().max() > 2:
        raise ValueError("the airport record has blank, repeated or missing days")
    if not 200 < d.PRCP.sum() / 40 < 400 or not 25 < d.TMAX.mean() < 35:
        raise ValueError("the airport record is not in millimeters and degrees C")
    return d.interpolate()


def main() -> None:
    d = weather()
    n = d.index.dayofyear.to_numpy()
    lat = np.radians(32.13)
    tilt = 0.409 * np.sin(2 * np.pi * n / 365 - 1.39)
    sun = np.arccos(-np.tan(lat) * np.tan(tilt))
    light = 37.6 * (1 + .033 * np.cos(2 * np.pi * n / 365)) * (
        sun * np.sin(lat) * np.sin(tilt) + np.cos(lat) * np.cos(tilt) * np.sin(sun))
    thirst = .0023 * .408 * light * (d.TMAX + d.TMIN + 35.6) / 2 * np.sqrt((d.TMAX - d.TMIN).clip(lower=0))  # Hargreaves
    print("rain", round(d.PRCP.sum() / 40), "mm a year, reference evaporation", round(thirst.sum() / 40))
    for name, (room, use) in CASES.items():
        soil, caught, past = room / 2, 0.0, 0.0
        for rain, want in zip(d.PRCP, thirst, strict=True):
            came = min(HELD_MM, rain + STREET_PER_BASIN * RUNOFF * max(0.0, rain - LOST_MM))
            caught += came
            soil += came
            past += max(0.0, soil - room)
            soil = min(soil, room)
            soil -= min(soil, want * use * min(1.0, soil / (.5 * room)))
        print(f"{name}: caught {caught / 40:.0f} mm a year, past the roots {past / caught:.0%}, or "
              f"{past / 40 / 304.8:.2f} acre feet a year for each acre of basin")


if __name__ == "__main__":
    main()
