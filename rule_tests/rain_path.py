"""How rain changes year by year in each climate, from the LOCA2 climate models. Writes models/rain_path.json.

Each climate is the average of five of the 24 models, ranked by the change in yearly rain over the town: the five
driest, the five in the middle and the five wettest. Values are 30 year averages against 1985 to 2014.
    python -m rule_tests.rain_path
"""

import json
from pathlib import Path

import pandas as pd

FOLDER = Path("data/raw/v5/loca2/zone_monthly")
SEASONS = {"summer": range(7, 10), "winter": (12, 1, 2, 3)}


def main() -> None:
    files = sorted(FOLDER.glob("*.pr.csv"))
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[d.zone == "urban"]
    if d.value.isna().any() or d.duplicated(["model", "year", "month"]).any() or d.model.nunique() != 24:
        raise ValueError("a blank, repeated or missing climate model record")
    d["mm"] = d.value * 86400 * d.days
    t = d.pivot_table(index="model", columns=["year", "month"], values="mm")
    if t.isna().any().any() or t.shape[1] != 151 * 12:
        raise ValueError("a climate model does not have every month from 1950 to 2100")

    def change(months, first, last):
        def total(a, b):
            return t.loc[:, [(y, m) for y in range(a, b + 1) for m in months]].sum(axis=1) / (b - a + 1)
        return 100 * (total(first, last) / total(1985, 2014) - 1)

    ranked = change(range(1, 13), 2071, 2100).sort_values().index
    groups = {"dry": ranked[:5], "middle": ranked[10:15], "wetter": ranked[-5:]}
    path = {climate: {season: [round(float(change(months, y - 15, y + 14)[models].mean()), 2) for y in range(2026, 2087)]
                      for season, months in SEASONS.items()} for climate, models in groups.items()}
    out = {"first_year": 2026, "models": {k: list(v) for k, v in groups.items()}, "path": path}
    Path("models/rain_path.json").write_text(json.dumps(out, indent=1) + "\n")
    for climate, p in path.items():
        print(climate, {s: [v[i] for i in (0, 15, 30, 45, 60)] for s, v in p.items()}, "for 2026, 2041, 2056, 2071, 2086")


if __name__ == "__main__":
    main()
