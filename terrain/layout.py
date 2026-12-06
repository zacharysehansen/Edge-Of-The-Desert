"""Ticket 03: table layout. The screen is fixed; the scale follows from fitting
the valley onto it, and the table extends as far as the surrounding terrain."""

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from pyproj import Transformer

from terrain.dem import UTM_12N, utm_crop_box

Box = tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax), UTM metres
SIDES = ("north", "east", "south", "west")
SIDE_RULES = ("crest", "strip", "full", "none")
SCALE_STEP = 500  # the scale is rounded up to a multiple of this, so the valley fills the screen


@dataclass(frozen=True)
class Trim:
    """How each side of the table ends (ticket 05).

    crest  keep the slopes that drain toward the screen, plus `margin_m` beyond the crest
    strip  a flat strip of valley `strip_mm` wide beyond the opening
    full   keep everything out to the table's rectangular edge
    none   no printed terrain on this side
    """

    sides: dict = field(default_factory=lambda: {s: "crest" for s in SIDES})
    margin_m: float = 1000.0
    strip_mm: float = 60.0
    smooth_mm: float = 15.0
    keep: tuple = ()  # lon/lat polygons always kept, overriding the crest line
    cut: tuple = ()  # lon/lat polygons always cut


@dataclass(frozen=True)
class Layout:
    name: str
    title: str
    extent: Box  # lon/lat (west, south, east, north): full area including mountains beyond the screen
    valley: Box  # lon/lat: what the screen shows; scale derives from fitting this onto the screen
    screen_diagonal_in: float  # the physical screen's diagonal in inches
    screen_aspect: tuple[int, int]
    orientation: str  # "ew": the screen's long side runs east-west; "ns": north-south
    trim: Trim = field(default_factory=Trim)

    @property
    def valley_utm(self) -> Box:
        return utm_crop_box(*self.valley)

    @property
    def screen_mm(self) -> tuple[float, float]:
        """Display area as (east-west, north-south) millimetres."""
        a, b = self.screen_aspect
        diag_mm = self.screen_diagonal_in * 25.4
        long_mm, short_mm = diag_mm * a / math.hypot(a, b), diag_mm * b / math.hypot(a, b)
        return (long_mm, short_mm) if self.orientation == "ew" else (short_mm, long_mm)

    @property
    def scale(self) -> float:
        """Scale denominator at which the valley just fits on the screen, rounded up."""
        xmin, ymin, xmax, ymax = self.valley_utm
        sw, sh = self.screen_mm
        fit = max((xmax - xmin) * 1000 / sw, (ymax - ymin) * 1000 / sh)
        return math.ceil(fit / SCALE_STEP) * SCALE_STEP

    @property
    def table_utm(self) -> Box:
        """Ground the table covers: the extent's UTM bounding box."""
        return utm_crop_box(*self.extent)

    @property
    def table_mm(self) -> tuple[float, float]:
        """Table size in millimetres, derived from the extent at the screen's scale."""
        xmin, ymin, xmax, ymax = self.table_utm
        return ((xmax - xmin) * 1000 / self.scale, (ymax - ymin) * 1000 / self.scale)

    @property
    def screen_utm(self) -> Box:
        """Ground shown on the screen: the screen's size at scale, centred on the valley."""
        xmin, ymin, xmax, ymax = self.valley_utm
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        half_w, half_h = (d * self.scale / 1000 / 2 for d in self.screen_mm)
        return cx - half_w, cy - half_h, cx + half_w, cy + half_h

    def problems(self) -> list[str]:
        """Layout errors that make the design impossible, not just ugly."""
        sx0, sy0, sx1, sy1 = self.screen_utm
        tx0, ty0, tx1, ty1 = self.table_utm
        if sx0 < tx0 or sy0 < ty0 or sx1 > tx1 or sy1 > ty1:
            return ["the screen runs past the table's edge; widen the extent or shrink the valley"]
        return []

    def summary(self) -> list[str]:
        sw, sh = self.screen_mm
        tw, th = self.table_mm
        gx0, gy0, gx1, gy1 = self.screen_utm
        tx0, ty0, tx1, ty1 = self.table_utm
        return [
            f"scale 1:{self.scale:,.0f}",
            f'screen {self.screen_diagonal_in:g}" ({sw / 1000:.2f} x {sh / 1000:.2f} m) shows '
            f"{(gx1 - gx0) / 1000:.1f} x {(gy1 - gy0) / 1000:.1f} km",
            f"table {tw / 1000:.2f} x {th / 1000:.2f} m covers {(tx1 - tx0) / 1000:.1f} x {(ty1 - ty0) / 1000:.1f} km",
        ]


def load_layout(path: str | Path) -> Layout:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    ext, val, scr = raw["extent"], raw["valley"], raw["screen"]
    orientation = scr["orientation"]
    if orientation not in ("ew", "ns"):
        raise ValueError('screen.orientation must be "ew" or "ns"')
    a, b = (int(v) for v in scr["aspect"].split(":"))
    t = raw.get("trim", {})
    sides = {side: t.get(side, "crest") for side in SIDES}
    bad = {k: v for k, v in sides.items() if v not in SIDE_RULES}
    if bad:
        raise ValueError(f"trim sides must be one of {SIDE_RULES}: {bad}")
    trim = Trim(sides=sides, margin_m=t.get("margin_m", 1000.0), strip_mm=t.get("strip_mm", 60.0),
                smooth_mm=t.get("smooth_mm", 15.0),
                keep=tuple(tuple(map(tuple, poly)) for poly in t.get("keep", [])),
                cut=tuple(tuple(map(tuple, poly)) for poly in t.get("cut", [])))
    return Layout(
        name=raw["name"],
        title=raw["title"],
        extent=(ext["west"], ext["south"], ext["east"], ext["north"]),
        valley=(val["west"], val["south"], val["east"], val["north"]),
        screen_diagonal_in=float(scr["diagonal_in"]),
        screen_aspect=(max(a, b), min(a, b)),
        orientation=orientation,
        trim=trim,
    )


def to_utm(lon: float, lat: float) -> tuple[float, float]:
    return Transformer.from_crs("EPSG:4269", UTM_12N, always_xy=True).transform(lon, lat)
