"""Do June flow at Cortaro Road and soaking in before Trico Road predict the miles of river flowing in June?

Rule: miles = miles from the first outfall to Cortaro + the share of the Cortaro to Trico
stretch that the June flow reaches (flow over the flow that stretch soaks up).
Built on 2013 to 2018, checked on 2019 to 2024. Mark set before the run (December 24, 2026):
smaller squared error than the 2013 to 2018 average, with a 95% range (years resampled)
fully above zero. Run from the repo root: python -m rule_tests.river_june_miles
"""
import json

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry import shape

GAGES = {"cortaro": (-111.095875, 32.3507222), "trico": (-111.3019667, 32.47158889)}
FLOW = "data/raw/v5/usgs_streamflow/dv_wy2013_2024.rdb"


def june_flow() -> pd.DataFrame:
    rows = [line.rstrip("\n").split("\t")[1:4] for line in open(FLOW) if line.startswith("USGS")]
    d = pd.DataFrame(rows, columns=["site", "day", "cfs"])
    d["cfs"], d["day"] = pd.to_numeric(d.cfs), pd.to_datetime(d.day)
    assert d.notna().all().all() and not d.duplicated(["site", "day"]).any()
    d = d[d.day.dt.month == 6]
    assert (d.groupby(["site", d.day.dt.year]).size() == 30).all()
    q = d.groupby([d.day.dt.year, "site"]).cfs.mean().unstack()
    return q.rename(columns={"09486500": "cortaro", "09486520": "trico"})[["cortaro", "trico"]]


def stretch_miles() -> float:
    to_m = pyproj.Transformer.from_crs(4326, 32612, always_xy=True).transform
    lines = [shapely.force_2d(shape(f["geometry"]))
             for f in json.load(open("data/raw/v5/nhd_santacruz_rillito.geojson"))["features"]
             if f["properties"]["gnis_name"] == "Santa Cruz River"]
    parts = [shapely.transform(g, lambda p: np.column_stack(to_m(p[:, 0], p[:, 1]))) for g in lines]
    (x0, y0), (x1, y1) = (to_m(*GAGES[g]) for g in ("cortaro", "trico"))
    river = shapely.union_all(parts)
    ends = np.array([[x0, y0], [x1, y1]])
    axis = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    pieces = shapely.segmentize(river, 50)
    total = 0.0
    for line in shapely.get_parts(pieces):
        c = shapely.get_coordinates(line)
        along = (c - ends[0]) @ axis
        inside = (along[:-1] >= 0) & (along[1:] <= np.linalg.norm(ends[1] - ends[0])) & (along[:-1] >= 0)
        total += np.linalg.norm(np.diff(c, axis=0), axis=1)[inside].sum()
    return total / 1609.34


def main() -> None:
    seen = json.load(open("data/transcribed/hand_copied_values.json"))["living_river"]
    miles = pd.Series({int(y): m for y, m in seen["NW_JUNE_MILES"].items()})
    reach, q, d = seen["REACH_MILES"]["northwest"], june_flow().loc[2013:2024], stretch_miles()
    before = reach - d
    build, check = q.index <= 2018, q.index > 2018
    print(f"Cortaro to Trico {d:.1f} miles, reach {reach}")
    print(pd.concat([q.round(1), (q.cortaro - q.trico).round(1).rename("soaked"), miles.rename("miles")], axis=1))
    options = np.arange(15, 120, 0.5)
    rule = lambda flow, soak: before + d * np.minimum(1, flow / soak)  # noqa: E731
    m = miles.loc[q.index].values
    soak = options[np.argmin([((rule(q.cortaro.values[build], s) - m[build]) ** 2).sum() for s in options])]
    average = m[build].mean()
    e_average = (m[check] - average) ** 2
    e_rule = (m[check] - rule(q.cortaro.values[check], soak)) ** 2
    rng = np.random.default_rng(0)
    cut = [1 - e_rule[i].sum() / e_average[i].sum()
           for i in (rng.integers(0, check.sum(), check.sum()) for _ in range(5000))]
    low, high = np.percentile(cut, [2.5, 97.5])
    print(f"fitted soaking {soak} cfs; predicted {rule(q.cortaro.values[check], soak).round(1)}, "
          f"seen {m[check]}, average {average:.1f}")
    print(f"error cut {1 - e_rule.sum() / e_average.sum():+.0%} ({low:+.0%} to {high:+.0%}) "
          f"-> {'PASS' if low > 0 else 'FAIL'}")


if __name__ == "__main__":
    main()
