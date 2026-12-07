"""The three groundwater zones of the v5 budget.

Basis for each boundary (decided 2026-12-06, ticket 01):

- recharge zone: ADWR's Avra Valley subbasin, where CAP water is stored
  underground (CAVSARP, SAVSARP, Avra Valley Recharge Project), minus the
  river corridor.
- urban zone: ADWR's Upper Santa Cruz subbasin north of Pima Mine Road
  (about 32.00 degrees N), minus the river corridor. South of that road the
  subbasin is mines and pecan orchards whose water levels behave differently;
  that area is outside all three zones and enters the budget as flow across
  the boundary.
- river zone: within RIVER_HALF_WIDTH_M of the Santa Cruz River and the
  Rillito River (USGS NHD flowlines), inside the two subbasins and north of
  Pima Mine Road. One mile on each side is an assumption to revisit when
  ticket 02 shows where the ADWR model puts stream exchange.

Geometry is computed in a local flat projection centred on Tucson, which is
accurate to well under a percent over the AMA.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely import contains_xy
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from pipeline.paths import ZONES_FILE

ZONES = ("recharge", "urban", "river")
PIMA_MINE_ROAD_LAT = 32.00
RIVER_HALF_WIDTH_M = 1609.344  # one mile

_LAT0, _LON0 = 32.2, -111.0
_MX = 111_320.0 * math.cos(math.radians(_LAT0))
_MY = 110_574.0


def _to_m(xy):
    return np.column_stack(((xy[:, 0] - _LON0) * _MX, (xy[:, 1] - _LAT0) * _MY))


def _to_deg(xy):
    return np.column_stack((xy[:, 0] / _MX + _LON0, xy[:, 1] / _MY + _LAT0))


def transform(fn, geom):
    return shapely.transform(geom, fn)


to_m, to_deg = _to_m, _to_deg


def build(subbasins_geojson: Path, rivers_geojson: Path) -> dict:
    """Return {zone: shapely polygon in lon/lat}."""
    sb = {f["properties"]["NAME_ABBR"]: transform(to_m, shape(f["geometry"]))
          for f in json.loads(Path(subbasins_geojson).read_text())["features"]}
    lines = [transform(to_m, shape(f["geometry"]))
             for f in json.loads(Path(rivers_geojson).read_text())["features"]]
    north = transform(to_m, box(-112.5, PIMA_MINE_ROAD_LAT, -110.0, 33.5))
    both = unary_union([sb["AVR"], sb["USC"]]).intersection(north)
    river = unary_union(lines).buffer(RIVER_HALF_WIDTH_M).intersection(both)
    zones_m = {
        "recharge": sb["AVR"].difference(river),
        "urban": sb["USC"].intersection(north).difference(river),
        "river": river,
    }
    return {z: transform(to_deg, g) for z, g in zones_m.items()}


def save(zones: dict, path: Path = ZONES_FILE) -> None:
    feats = []
    for z, g in zones.items():
        area_km2 = transform(to_m, g).area / 1e6
        feats.append({"type": "Feature", "properties": {"zone": z, "area_km2": round(area_km2, 1)},
                      "geometry": mapping(g.simplify(0.0005))})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))


def load(path: Path = ZONES_FILE) -> dict:
    return {f["properties"]["zone"]: shape(f["geometry"])
            for f in json.loads(Path(path).read_text())["features"]}


def assign(lon, lat, zones: dict) -> np.ndarray:
    """Zone name for each point, or '' when it is in none of the zones."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.full(lon.shape, "", dtype=object)
    for z in ZONES:  # zones do not overlap, so order does not matter
        out[contains_xy(zones[z], lon, lat)] = z
    return out


def area_km2(zones: dict) -> dict:
    return {z: transform(to_m, g).area / 1e6 for z, g in zones.items()}


if __name__ == "__main__":
    from pipeline import fetch

    zs = build(fetch.subbasins(), fetch.rivers())
    save(zs)
    print({z: round(a) for z, a in area_km2(load()).items()})
