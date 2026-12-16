"""The stand in (tenth revision, three zones) scored on the two zone gravity form.

Run with  python -m pipeline.two_zone_gravity_standin . Added after the test,
December 16, 2026 (ticket 23). Not in the publication.

RULE, fixed before the run (2026-12-16). Exactly the gravity form of
two_zone_check.py: for each Tucson network interval (2016 to 2018, 2018 to
2019, 2019 to 2021), the recharge zone as measured, and the city as the urban
and river intervals combined by area (mean weighted by area, standard error
from the weighted errors). The stand in's city storage change is the urban and
river zones' storage change summed over their combined area. Statistic: sum of
squared z over the six, against the 95th percentile of chi square with six
degrees of freedom (12.59). The two zone model scored 11.7.

Writes publication/generated/two_zone_gravity_standin.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from pipeline import budget as B, revision8_report as r8, revision10_report as r10  # noqa: E402
from pipeline import validation as V  # noqa: E402
from pipeline.paths import GENERATED  # noqa: E402


def main():
    x, lv = r8.levels7()
    b, full, grav = x["b"], x["inputs"], x["grav"]
    s = B.setup_from_inputs(full[full.year <= B.CAL[1]], b["area_km2"], None, None, b["sy"], b["weights"])
    p7, _ = B.calibrate(s, lv, b["sy"].set_index("zone").loc[B.ZONES, "median"].values)
    f10, _ = r10.corrected(full, r10.clearwater())
    run = V.simulate(s, p7, f10)
    a = dict(zip(B.ZONES, s.area_acres))
    wa = np.array([a["urban"], a["river"]]) / (a["urban"] + a["river"])
    rows = []
    for (st, en), g in grav[grav.network == "tucson"].groupby(["start", "end"]):
        g = g.set_index("zone")
        m = (run["years"] > st) & (run["years"] <= en)
        dS = dict(zip(B.ZONES, run["dS"][m].sum(axis=0)))
        model = {"recharge": dS["recharge"] / a["recharge"],
                 "city": (dS["urban"] + dS["river"]) / (a["urban"] + a["river"])}
        meas = {"recharge": (g.loc["recharge", "mean_ft"], g.loc["recharge", "se_ft"]),
                "city": (wa @ g.loc[["urban", "river"], "mean_ft"].values,
                         float(np.sqrt((wa ** 2) @ (g.loc[["urban", "river"], "se_ft"].values ** 2))))}
        for z in ("recharge", "city"):
            mu, se = meas[z]
            rows.append({"start": st, "end": en, "zone": z, "measured_ft": mu, "se_ft": se,
                         "model_ft": model[z], "z": (model[z] - mu) / se})
    t = pd.DataFrame(rows)
    stat, cut = float((t.z ** 2).sum()), float(chi2.ppf(V.CHI2_LEVEL, len(t)))
    t.to_csv(GENERATED / "two_zone_gravity_standin.csv", index=False, float_format="%.3f")
    print(t.round(2).to_string())
    print(f"stand in: {stat:.1f} against {cut:.2f}: {'passes' if stat <= cut else 'fails'}")


if __name__ == "__main__":
    main()
