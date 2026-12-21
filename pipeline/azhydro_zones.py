"""AZ-Hydro groundwater pumping per zone and year from its 2 km rasters (eleventh revision).

The headline archive (Zenodo 10.5281/zenodo.19057935, az-hydro-headline.7z,
8.7 GB, CC BY 4.0) is solid 7z. The Total_GW rasters sit about 1.4 GB into
block 6 and the Irrigation_GW rasters about 2.8 GB into block 2, so only the
start of those two blocks is downloaded, with the archive's first 1 MB and last
8 MB, and placed at their offsets in a sparse file of the archive's size; 7z
then extracts the rasters, which come before the missing data.

    python -I pipeline/azhydro_zones.py extract <dir with head.bin tail.bin block2.bin block6.bin>
    python -m pipeline.azhydro_zones

The first writes the 1984 to 2024 Volume_AF rasters to data/raw/v5/azhydro/rasters/;
the second sums band 1 (the estimate) over the cells whose centers fall in each
zone and writes data/raw/v5/azhydro/zone_shares.csv.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/v5/azhydro"
RASTERS = RAW / "rasters"
SIZE = 8693818331
OFFSETS = {"block2.bin": 907955347, "block6.bin": 3251877727}
YEARS = range(1984, 2025)
INNER = "Data/Outputs/ML_Model_All_Wells_2000m/Full_Prediction_XGBRF/{cat}_Rasters/Volume_AF/{cat}_{y}_AF.tif"
CATS = ("Total_GW", "Irrigation_GW")


def extract(parts: Path) -> None:
    sparse = parts / "sparse.7z"
    with sparse.open("wb") as f:
        f.truncate(SIZE)
        f.seek(0)
        f.write((parts / "head.bin").read_bytes())
        for name, off in OFFSETS.items():
            f.seek(off)
            f.write((parts / name).read_bytes())
        tail = (parts / "tail.bin").read_bytes()
        f.seek(SIZE - len(tail))
        f.write(tail)
    RASTERS.mkdir(parents=True, exist_ok=True)
    names = [INNER.format(cat=c, y=y) for c in CATS for y in YEARS]
    subprocess.run(["7z", "e", "-y", f"-o{RASTERS}", str(sparse), *names], check=False)
    missing = [n for n in names if not (RASTERS / Path(n).name).exists()]
    print(f"{len(names) - len(missing)} of {len(names)} rasters extracted; missing {missing[:3]}")


def zone_sums():
    import numpy as np
    import pandas as pd
    from osgeo import gdal, osr

    from pipeline import zones as Z

    zs = Z.load()
    rows, cell_zone = [], None
    for cat in CATS:
        for y in YEARS:
            ds = gdal.Open(str(RASTERS / f"{cat}_{y}_AF.tif"))
            band = ds.GetRasterBand(1)
            v = band.ReadAsArray().astype(float)
            if v.size == 0 or ds.RasterCount != 6:
                raise ValueError(f"{cat} {y}: unexpected raster ({v.shape}, {ds.RasterCount} bands)")
            empty = ~np.isfinite(v)
            nd = band.GetNoDataValue()
            if nd is not None and np.isfinite(nd):
                empty |= v == nd
            if (v[~empty] < 0).any():
                raise ValueError(f"{cat} {y}: negative pumping")
            # empty cells (no value): counted as zero and reported per zone; the archive does not define
            # them. Likely cells with no registered well that year (their number falls as wells are drilled).
            v[empty] = 0.0
            if cell_zone is None:
                gt = ds.GetGeoTransform()
                ny, nx = v.shape
                xs = gt[0] + (np.arange(nx) + 0.5) * gt[1]
                ys = gt[3] + (np.arange(ny) + 0.5) * gt[5]
                X, Y = np.meshgrid(xs, ys)
                src = osr.SpatialReference(wkt=ds.GetProjection())
                dst = osr.SpatialReference()
                dst.ImportFromEPSG(4326)
                dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                tr = osr.CoordinateTransformation(src, dst)
                ll = np.array(tr.TransformPoints(np.c_[X.ravel(), Y.ravel()]))
                cell_zone = np.asarray(Z.assign(ll[:, 0], ll[:, 1], zs), dtype=object).reshape(v.shape)
                print({z: int((cell_zone == z).sum()) for z in Z.ZONES}, "cells per zone")
            for z in Z.ZONES:
                rows.append({"category": cat, "year": y, "zone": z, "af": float(v[cell_zone == z].sum()),
                             "empty_cells": int(empty[cell_zone == z].sum()), "cells": int((cell_zone == z).sum())})
    r = pd.DataFrame(rows)
    t = r.pivot_table(index=["year", "zone"], columns="category", values="af").reset_index()
    e = r[r.category == "Total_GW"][["year", "zone", "empty_cells", "cells"]]
    t = t.merge(e, on=["year", "zone"])
    t["Non_Irrigation_GW"] = t["Total_GW"] - t["Irrigation_GW"]
    t.to_csv(RAW / "zone_shares.csv", index=False, float_format="%.1f")
    print(t[t.year.isin([1990, 2008, 2015, 2024])].round(0).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "extract":
        extract(Path(sys.argv[2]))
    else:
        zone_sums()
