"""Average acres of a golf course in Tucson, from OpenStreetMap outlines. An outline that covers others is not counted.

Run from the repo root: python -m rule_tests.golf_course_acres
"""
import json

import numpy as np
import pyproj
import shapely
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import polygonize, unary_union

ACRE = 4046.8564


def main() -> None:
    to = pyproj.Transformer.from_crs(4326, 32612, always_xy=True).transform

    def flat(g):
        return shapely.transform(shapely.force_2d(g), lambda p: np.column_stack(to(p[:, 0], p[:, 1])))
    areas = json.load(open("data/areas/areas.geojson"))["features"]
    town = flat(shape(next(f for f in areas if f["properties"]["name"] == "Tucson town area")["geometry"])).buffer(0)
    courses = {}
    for x in json.load(open("data/raw/v5/golf/osm_golf.json"))["elements"]:
        if x.get("tags", {}).get("leisure") != "golf_course":
            continue
        name = f"{x['tags'].get('name', 'no name')} ({x['id']})"
        rings = [x["geometry"]] if x.get("geometry") else [
            m["geometry"] for m in x["members"] if m.get("role") == "outer" and m.get("geometry")]
        lines = [[(p["lon"], p["lat"]) for p in r] for r in rings]
        whole = [Polygon(q) for q in lines if q[0] == q[-1]]
        parts = list(polygonize(unary_union([LineString(q) for q in lines if q[0] != q[-1]])))
        g = flat(unary_union(whole + parts)).buffer(0)
        if g.is_empty:
            raise ValueError(f"no outline for {name}")
        if g.intersection(town).area > g.area / 2:
            courses[name] = g
    covers = [n for n, g in courses.items()
              if any(m != n and h.area < g.area and h.intersection(g).area > 0.9 * h.area for m, h in courses.items())]
    single = {n: g.area / ACRE for n, g in courses.items() if n not in covers}
    print("in town", len(courses), "left out because they cover other outlines", covers)
    print("counted", len(single), "smallest", sorted((round(a), n) for n, a in single.items())[:4],
          "largest", sorted((round(a), n) for n, a in single.items())[-3:])
    print(f"mean {np.mean(list(single.values())):.0f} acres, median {np.median(list(single.values())):.0f}, "
          f"all outlines together {unary_union(list(courses.values())).area / ACRE:.0f}")


if __name__ == "__main__":
    main()
