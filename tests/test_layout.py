"""Ticket 03: layout maths and preview rendering (synthetic DEM, no network)."""

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

from terrain.dem import utm_crop_box
from terrain.layout import SCALE_STEP, Layout, load_layout
from terrain.preview import render_preview

REPO = Path(__file__).resolve().parent.parent


def layout(orientation="ew", valley=(-111.06, 32.15, -110.72, 32.33),
           extent=(-111.18, 32.08, -110.50, 32.45), diagonal=75) -> Layout:
    return Layout("t", "Test", extent, valley, diagonal, (16, 9), orientation)


def test_screen_size_follows_diagonal_and_orientation():
    w, h = layout("ew", diagonal=40).screen_mm
    assert np.hypot(w, h) == pytest.approx(40 * 25.4)
    assert w / h == pytest.approx(16 / 9)
    assert layout("ns", diagonal=40).screen_mm == pytest.approx((h, w))


def test_scale_fits_valley_on_screen():
    lay = layout()
    assert lay.scale % SCALE_STEP == 0
    vx0, vy0, vx1, vy1 = lay.valley_utm
    sx0, sy0, sx1, sy1 = lay.screen_utm
    # Valley fits within the screen
    assert sx0 <= vx0 and sy0 <= vy0 and sx1 >= vx1 and sy1 >= vy1
    # Screen ground size / screen physical size = scale
    assert (sx1 - sx0) * 1000 / lay.screen_mm[0] == pytest.approx(lay.scale)


def test_table_covers_extent():
    lay = layout()
    ex0, ey0, ex1, ey1 = utm_crop_box(*lay.extent)
    tx0, ty0, tx1, ty1 = lay.table_utm
    assert tx0 <= ex0 + 1e-6 and ty0 <= ey0 + 1e-6
    assert tx1 >= ex1 - 1e-6 and ty1 >= ey1 - 1e-6
    assert lay.problems() == []


def test_screen_past_the_table_is_a_problem():
    # Valley wider than the extent puts the screen past the table's edge
    assert layout(valley=(-111.20, 32.05, -110.40, 32.50),
                  extent=(-111.10, 32.10, -110.60, 32.40)).problems()


@pytest.mark.parametrize("path", sorted((REPO / "config" / "layouts").glob("*.toml")))
def test_shipped_layouts_are_valid(path):
    lay = load_layout(path)
    assert lay.problems() == []
    assert 10_000 < lay.scale < 100_000


def test_preview_renders_from_a_dem(tmp_path):
    lay = layout()
    x0, y0, x1, y1 = lay.table_utm
    res, pad = 100.0, 6000.0
    w, h = int((x1 - x0 + 2 * pad) / res), int((y1 - y0 + 2 * pad) / res)
    dem = tmp_path / "dem.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(dem), w, h, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((x0 - pad, res, 0, y1 + pad, 0, -res))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(26912)
    ds.SetProjection(srs.ExportToWkt())
    yy, xx = np.mgrid[0:h, 0:w]
    ds.GetRasterBand(1).WriteArray(700 + 2000 * np.exp(-((xx - w / 2) ** 2 + (yy - h / 4) ** 2) / 500))
    ds = None
    out = tmp_path / "p.png"
    render_preview(lay, dem, None, out)
    assert out.exists() and out.stat().st_size > 10_000
