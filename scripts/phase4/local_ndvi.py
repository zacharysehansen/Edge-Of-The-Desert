"""Greenness and paving in the Tucson basin itself, not the eight-county region.

The local tier borrows its NDVI constants from the regional measurement
(scripts/phase4/local_structural_params.py says so: "NDVI CSV is a regional
aggregate; local NDVI requires pixel-level extraction").  This script does the
pixel-level extraction for the local domain (scripts/phase1/local_region.py:
four HUC8 watersheds clipped to Pima County) and reports:

  1. the basin's monthly and annual mean NDVI, 2000-2023, beside the regional
     series, with the trend in each;
  2. the basin's impervious cover each year from Annual NLCD, 2000-2023;
  3. the impervious -> NDVI slope estimated inside the basin only, by the same
     cell-against-itself difference-in-differences ndvi_endpoints.py uses for
     the region (2000-04 vs 2019-23 NDVI; 2001 vs 2021 impervious);
  4. basin endpoints: mean NDVI of unpaved cells and the paved-cell endpoint.

It measures; it changes no engine constant.  Output: model/local_ndvi.json.

    python -m scripts.phase4.local_ndvi

Everything is computed on the regional MODIS grid, so the cached per-year NLCD
arrays in data/processed/ndvi_endpoints_cache are reused as they are; the basin
is a mask on that grid.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from osgeo import gdal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase1"))
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

import ndvi_endpoints as ne  # noqa: E402
from local_region import load_local_boundary  # noqa: E402

log = logging.getLogger("local_ndvi")
OUTPUT = ROOT / "model" / "local_ndvi.json"
LOCAL_CACHE = ROOT / "data" / "processed" / "local_ndvi_cache"
UNPAVED_MAX_PCT = 1.0   # a cell counts as unpaved below this impervious percent
SQ_M_PER_CELL = ne.RES * ne.RES


def basin_mask(bounds, nx, ny) -> tuple[np.ndarray, Path]:
    """The local domain rasterised onto the regional MODIS grid."""
    LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
    cutline = LOCAL_CACHE / "local_sinu.gpkg"
    load_local_boundary().to_crs(ne.SINU).to_file(cutline, driver="GPKG")
    drv = gdal.GetDriverByName("MEM")
    ds = drv.Create("", nx, ny, 1, gdal.GDT_Byte)
    ds.SetGeoTransform((bounds[0], ne.RES, 0, bounds[3], 0, -ne.RES))
    from osgeo import osr
    srs = osr.SpatialReference()
    srs.ImportFromProj4(ne.SINU)
    ds.SetProjection(srs.ExportToWkt())
    vec = gdal.OpenEx(str(cutline))
    gdal.RasterizeLayer(ds, [1], vec.GetLayer(0), burn_values=[1])
    mask = ds.GetRasterBand(1).ReadAsArray().astype(bool)
    return mask, cutline


def granules_by_month() -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(ne.MODIS_DIR.glob("MOD13A3*.hdf")):
        out[ne.month_of(p)].append(p)
    return dict(out)


def trend_per_decade(years: np.ndarray, values: np.ndarray) -> dict:
    slope, se = ne._ols_robust(values, years.astype(float))  # noqa: SLF001
    return {"per_decade": slope * 10, "se_per_decade": se * 10,
            "t": slope / se if se else float("nan")}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bounds, nx, ny, _ = ne.region_grid()
    mask, cutline = basin_mask(bounds, nx, ny)
    log.info("Basin: %d MODIS cells (%.0f km2)", mask.sum(), mask.sum() * SQ_M_PER_CELL / 1e6)

    # 1. Monthly basin NDVI, clipped to the basin by the warp's cutline.
    granules = granules_by_month()
    monthly = {}
    for i, ym in enumerate(sorted(granules)):
        arr = ne.ndvi_for(granules[ym], bounds, nx, ny, cutline)
        vals = arr[mask & np.isfinite(arr)]
        monthly[ym] = (float(vals.mean()), int(vals.size))
        if i % 48 == 0:
            log.info("  %s: basin NDVI %.4f over %d cells", ym, *monthly[ym])
    m = pd.DataFrame(
        [(k, v[0], v[1]) for k, v in monthly.items()], columns=["month", "ndvi", "n_cells"]
    )
    m["year"] = m["month"].str[:4].astype(int)
    full_years = m.groupby("year").filter(lambda g: len(g) == 12)
    annual = full_years.groupby("year")["ndvi"].mean()

    regional = pd.read_csv(ROOT / "data" / "Final" / "ndvi_monthly.csv")
    date_col = next(c for c in regional.columns if c.lower() in ("year_month", "date", "month"))
    ndvi_col = next(c for c in regional.columns if c.lower().startswith("ndvi"))
    regional["year"] = regional[date_col].astype(str).str[:4].astype(int)
    reg_annual = regional[regional["year"].isin(annual.index)].groupby("year")[ndvi_col].mean()

    # 2. Basin impervious cover, every NLCD year on the cached regional grid.
    imperv = {}
    for year in range(2000, 2024):
        arr = ne.impervious_for(year, bounds, nx, ny)
        if arr is None:
            continue
        vals = arr[mask & np.isfinite(arr)]
        imperv[year] = {
            "mean_impervious_pct": float(vals.mean()),
            "paved_acres": float(vals.sum() / 100 * SQ_M_PER_CELL / ne.SQ_M_PER_ACRE),
            "n_cells": int(vals.size),
        }

    # 3. Difference-in-differences inside the basin only.
    early = ne.window_mean_ndvi(granules, ne.EARLY_YEARS, bounds, nx, ny, cutline)
    late = ne.window_mean_ndvi(granules, ne.LATE_YEARS, bounds, nx, ny, cutline)
    imp_e = ne.impervious_for(ne.DID_EARLY_IMPERVIOUS_YEAR, bounds, nx, ny)
    imp_l = ne.impervious_for(ne.DID_LATE_IMPERVIOUS_YEAR, bounds, nx, ny)
    d_ndvi = (late - early)[mask]
    d_imp = ((imp_l - imp_e) / 100.0)[mask]
    keep = np.isfinite(d_ndvi) & np.isfinite(d_imp)
    slope, se = ne._ols_robust(d_ndvi[keep], d_imp[keep])  # noqa: SLF001
    urbanised = keep & (d_imp > ne.URBANISED_MIN_POINTS / 100)
    control = keep & (d_imp < 0.005)  # noqa: PLR2004

    # 4. Basin endpoints from the late window.
    late_b, imp_l_b = late[mask], imp_l[mask]
    ok = np.isfinite(late_b) & np.isfinite(imp_l_b)
    unpaved = ok & (imp_l_b < UNPAVED_MAX_PCT)
    cross = ne.fit(late_b, imp_l_b)

    years = np.array(annual.index)
    result = {
        "domain": "HUC8 15050301-04 clipped to Pima County (scripts/phase1/local_region.py)",
        "basin_cells": int(mask.sum()),
        "ndvi_annual": {
            "basin": {int(y): float(v) for y, v in annual.items()},
            "regional": {int(y): float(v) for y, v in reg_annual.items()},
            "basin_trend": trend_per_decade(years, annual.values),
            "regional_trend": trend_per_decade(np.array(reg_annual.index), reg_annual.values),
            "basin_minus_regional_mean": float((annual - reg_annual).mean()),
        },
        "ndvi_monthly_basin": {k: v[0] for k, v in monthly.items()},
        "impervious_by_year": imperv,
        "did": {
            "early_years": [min(ne.EARLY_YEARS), max(ne.EARLY_YEARS)],
            "late_years": [min(ne.LATE_YEARS), max(ne.LATE_YEARS)],
            "n_cells": int(keep.sum()),
            "slope": slope, "se": se, "t": slope / se if se else float("nan"),
            "urbanised": {
                "n": int(urbanised.sum()),
                "mean_d_ndvi": float(d_ndvi[urbanised].mean()) if urbanised.any() else None,
                "mean_d_impervious_pts": float(d_imp[urbanised].mean() * 100) if urbanised.any() else None,
            },
            "control": {"n": int(control.sum()), "mean_d_ndvi": float(d_ndvi[control].mean())},
            "regional_slope_for_comparison": -0.03556435543830342,
        },
        "endpoints": {
            "ndvi_unpaved_mean": float(late_b[unpaved].mean()),
            "n_unpaved_cells": int(unpaved.sum()),
            "cross_section_fit": cross,
            "regional_values_in_use": {"ndvi_natural": 0.2167, "ndvi_impervious": 0.1811356445616966},
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2))
    log.info("Wrote %s", OUTPUT)

    a = result["ndvi_annual"]
    log.info("\nBasin NDVI %d-%d: %.4f -> %.4f; trend %+.4f per decade (t=%.2f)",
             years[0], years[-1], annual.iloc[0], annual.iloc[-1],
             a["basin_trend"]["per_decade"], a["basin_trend"]["t"])
    log.info("Regional trend %+.4f per decade (t=%.2f); basin is %+.4f vs regional on average",
             a["regional_trend"]["per_decade"], a["regional_trend"]["t"], a["basin_minus_regional_mean"])
    first, last = min(imperv), max(imperv)
    log.info("Basin impervious: %.2f%% (%d) -> %.2f%% (%d); paved acres %.0f -> %.0f",
             imperv[first]["mean_impervious_pct"], first, imperv[last]["mean_impervious_pct"], last,
             imperv[first]["paved_acres"], imperv[last]["paved_acres"])
    d = result["did"]
    log.info("Basin DiD slope %.4f (se %.4f, t=%.2f, n=%d); regional %.4f",
             d["slope"], d["se"], d["t"], d["n_cells"], d["regional_slope_for_comparison"])
    log.info("Basin unpaved NDVI %.4f (n=%d); regional ndvi_natural in use 0.2167",
             result["endpoints"]["ndvi_unpaved_mean"], result["endpoints"]["n_unpaved_cells"])


if __name__ == "__main__":
    main()
