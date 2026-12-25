"""Write models/wildfire_rule.json: the rain rule that passed its test, fitted to all years, 1992 to 2024.

The test itself is data/raw/v5/wildfire/fire_rain_test.py. This uses its data and its fit.
Run from the repo root: python -m rule_tests.fit_wildfire_rule
"""
import contextlib
import io
import json
from pathlib import Path

import numpy as np

TEST = "data/raw/v5/wildfire/fire_rain_test.py"
OUT = "models/wildfire_rule.json"
DRAWS = 5000  # with 1,000 the top of the wetter range moved between 119 and 140 with the random seed


def main() -> None:
    said, t = io.StringIO(), {}
    with contextlib.redirect_stdout(said):
        exec(Path(TEST).read_text(), t)
    if "PASS" not in said.getvalue():
        raise ValueError("the rain test did not pass")
    x, fires, years = t["X"], t["z"], t["Y"]
    if len(years) != 33 or np.isnan(x).any() or fires.sum() != 245:
        raise ValueError("the fire or rain record is not the one that was tested")
    rng = np.random.default_rng(0)
    draws = [t["fit"](x[i], fires[i]) for i in rng.integers(0, len(years), (DRAWS, len(years)))]
    rule = {
        "about": "log(fires) = a + b x (winter rain - 150) / 50 + c x (rain of the summer before - 150) / 50, in mm. "
                 "The change is averaged over the rain of 1992 to 2024. Draws are the same fit with years resampled.",
        "winter_mm": [round(v, 2) for v in t["W"].tolist()],
        "summer_before_mm": [round(v, 2) for v in t["S"].tolist()],
        "fit": [round(v, 5) for v in t["fit"](x, fires).tolist()],
        "draws": [[round(v, 4) for v in d.tolist()] for d in draws],
    }
    Path(OUT).write_text(json.dumps(rule, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
