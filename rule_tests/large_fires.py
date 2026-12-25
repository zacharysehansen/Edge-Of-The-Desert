"""How heat changes large fires within 100 km of Tucson in each climate. Writes models/large_fires.json.

The rule was built on fires of 1,000 acres or more from 1984 to 2010 and checked on 2011 to 2024: a rate for each
calendar month, and one slope on how much hotter than usual that month is. Each climate uses the same five climate
models as its rain. Values are 30 year averages, as a percent change from the 30 years around 2026.
    python -m rule_tests.large_fires
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path("data/raw/v5/loca2/zone_monthly")
# From the test, built on 1984 to 2010: fires a month at usual heat, and the slope for each degree C with its error
RATE = {1: .04136, 2: .04136, 3: .06724, 4: .27202, 5: .83053, 6: 1.56841, 7: .56458, 8: .14361, 9: 0, 10: .0344,
        11: .04136, 12: .04136}
SLOPE, ERROR = 0.2465, 0.0899


def main() -> None:
    models = json.loads(Path("models/rain_path.json").read_text())["models"]
    d = pd.concat([pd.read_csv(f) for f in sorted(FOLDER.glob("*.tasmax.csv"))])
    if d.value.isna().any() or d.duplicated(["model", "year", "month", "zone"]).any() or set(d.units) != {"K"}:
        raise ValueError("a blank, repeated or mislabeled temperature record")
    t = d.pivot_table(index=["model", "year"], columns="month", values="value", aggfunc="mean")
    needed = {m for group in models.values() for m in group}
    if t.isna().any().any() or t.groupby("model").size().ne(151).any() or not needed <= set(d.model):
        raise ValueError("a climate model does not have every month from 1950 to 2100")
    rate, out = np.array([RATE[m] for m in t.columns]), {}
    for climate, group in models.items():
        ends = {}
        for end, slope in (("low", SLOPE - 1.96 * ERROR), ("middle", SLOPE), ("high", SLOPE + 1.96 * ERROR)):
            paths = []
            for model in group:
                q = t.loc[model]
                usual = q.loc[1985:2014].mean()
                fires = (np.exp(slope * (q - usual)) * rate).sum(axis=1)
                paths.append([fires.loc[y - 15:y + 14].mean() for y in range(2026, 2087)])
            p = np.mean(paths, axis=0)
            ends[end] = [round(float(v), 2) for v in 100 * (p / p[0] - 1)]
        out[climate] = ends
        print(climate, {e: [v[i] for i in (0, 15, 30, 45, 60)] for e, v in ends.items()}, "for 2026, 2041, 2056, 2071, 2086")
    Path("models/large_fires.json").write_text(json.dumps({"first_year": 2026, "path": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
