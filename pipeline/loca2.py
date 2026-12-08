"""LOCA2 monthly zone means for ticket 09 (climate futures).

Run with  python -m pipeline.loca2  (downloads about 15 GB, keeps about 10 MB).

Rules fixed in the methodology ("How the climate futures are built", commit
c26c410) before any LOCA2 data was downloaded:
- SSP2 4.5 only; each of the 27 models gives one run, its first member (in
  the server's listing order) that has both historical and ssp245.
- pr, tasmax and tasmin monthly files on the 1/16 degree grid (region s_west).
- Zone mean = mean over grid cells whose centers fall inside the zone,
  weighted by cell area (cos latitude).

Each file is downloaded to a temporary path, reduced to monthly zone means and
deleted. Results go to data/raw/v5/loca2/zone_monthly/<model>.<member>.<exp>.<var>.csv
(one row per month and zone), so the step resumes where it stopped.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.paths import RAW

BASE = "https://cirrus.ucsd.edu/~pierce/LOCA2/CONUS_regions_split/"
REGION, GRID = "s_west", "0p0625deg"
EXPERIMENTS = ("historical", "ssp245")
VARS = ("pr", "tasmax", "tasmin")
OUT = RAW / "loca2" / "zone_monthly"
ZONES_FILE = Path(__file__).with_name("zones.geojson")
UA = {"User-Agent": "Mozilla/5.0 (edge-of-the-desert research pipeline)"}


def _list(url: str) -> list[str]:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=UA)
            html = urllib.request.urlopen(req, timeout=120).read().decode()
            return [h for h in re.findall(r'href="([^"?/][^"]*)"', html)]
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"cannot list {url}")


def models() -> list[str]:
    return [h.rstrip("/") for h in _list(BASE) if h.endswith("/")]


def first_member(model: str) -> str | None:
    root = f"{BASE}{model}/{REGION}/{GRID}/"
    for m in [h.rstrip("/") for h in _list(root) if h.endswith("/")]:
        exps = [h.rstrip("/") for h in _list(f"{root}{m}/")]
        if all(e in exps for e in EXPERIMENTS):
            return m
    return None


def monthly_files(model: str, member: str, exp: str, var: str) -> list[str]:
    d = f"{BASE}{model}/{REGION}/{GRID}/{member}/{exp}/{var}/"
    names = [h for h in _list(d) if h.endswith(".nc") and ".monthly." in h
             and ".clim." not in h and ".yearly" not in h]
    if not names:
        # some runs post only daily files; they are summed to months in reduce_file
        names = [h for h in _list(d) if h.endswith(".nc") and ".monthly" not in h
                 and ".clim." not in h and ".yearly" not in h]
    if not names:
        raise RuntimeError(f"no monthly or daily files in {d}")
    return [d + n for n in sorted(names)]


def zone_weights(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """Area weights (cos latitude) of cells whose centers fall in each zone."""
    from shapely import contains_xy
    from shapely.geometry import shape

    g = json.loads(ZONES_FILE.read_text())
    lon180 = np.where(lon > 180, lon - 360, lon)
    LO, LA = np.meshgrid(lon180, lat)
    out = {}
    for f in g["features"]:
        inside = contains_xy(shape(f["geometry"]), LO, LA)
        w = np.where(inside, np.cos(np.deg2rad(LA)), 0.0)
        out[f["properties"]["zone"]] = w
    return out


def reduce_file(path: Path, var: str) -> pd.DataFrame:
    import xarray as xr

    d = xr.open_dataset(path, engine="netcdf4",
                        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    name = [v for v in d.data_vars if v.startswith(var)][0]
    lat, lon = d.lat.values, d.lon.values
    # only the box around the zones is read from disk
    iy = np.where((lat > 31.2) & (lat < 33.0))[0]
    ix = np.where((np.where(lon > 180, lon - 360, lon) > -111.8)
                  & (np.where(lon > 180, lon - 360, lon) < -110.3))[0]
    sub = d[name].isel(lat=slice(iy[0], iy[-1] + 1), lon=slice(ix[0], ix[-1] + 1))
    x = sub.values.astype(float)
    units = d[name].attrs.get("units", "")
    w = zone_weights(sub.lat.values, sub.lon.values)
    t = d.time.values
    daily = len(t) > 1 and (t[1] - t[0]).days < 20
    if daily:
        # daily means to monthly means of the daily rate (temperatures) or of the
        # daily rate (precipitation, summed later as mean rate times days)
        ym = pd.MultiIndex.from_arrays([[c.year for c in t], [c.month for c in t]])
        g = pd.DataFrame(x.reshape(len(t), -1)).groupby(ym)
        x = g.mean().values.reshape(-1, *x.shape[1:])
        days = g.size().values
        keys = g.mean().index
        t = None
    rows = []
    for z, wz in w.items():
        ok = np.isfinite(x) & (wz[None] > 0)
        v = np.where(ok, x, 0.0)
        m = (v * wz[None]).sum(axis=(1, 2)) / (np.where(ok, wz[None], 0.0)).sum(axis=(1, 2))
        if daily:
            yr, mo, dd = [k[0] for k in keys], [k[1] for k in keys], days
        else:
            yr, mo, dd = [c.year for c in t], [c.month for c in t], [c.daysinmonth for c in t]
        rows.append(pd.DataFrame({"year": yr, "month": mo,
                                  "days": dd, "zone": z, "value": m,
                                  "cells": int((wz > 0).sum()), "units": units}))
    d.close()
    return pd.concat(rows, ignore_index=True)


def fetch_one(model: str, member: str, exp: str, var: str) -> Path:
    out = OUT / f"{model}.{member}.{exp}.{var}.csv"
    if out.exists():
        return out
    parts = []
    for url in monthly_files(model, member, exp, var):
        with tempfile.TemporaryDirectory(dir=OUT.parent) as td:
            p = Path(td) / "f.nc"
            for attempt in range(5):
                try:
                    req = urllib.request.Request(url, headers=UA)
                    with urllib.request.urlopen(req, timeout=600) as r, open(p, "wb") as f:
                        while chunk := r.read(1 << 22):
                            f.write(chunk)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(10 * (attempt + 1))
            parts.append(reduce_file(p, var))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["year", "month", "zone"])
    df.insert(0, "experiment", exp)
    df.insert(0, "member", member)
    df.insert(0, "model", model)
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp, index=False, float_format="%.6g")
    tmp.rename(out)
    return out


def runs() -> pd.DataFrame:
    path = RAW / "loca2" / "runs.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = [{"model": m, "member": first_member(m)} for m in models()]
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def main(workers: int = 4):
    OUT.mkdir(parents=True, exist_ok=True)
    r = runs()
    print(r.to_string())
    if r.member.isna().any():
        print("models without a run having both experiments:", r[r.member.isna()].model.tolist())
    jobs = [(m, mem, e, v) for m, mem in zip(r.model, r.member) if isinstance(mem, str)
            for e in EXPERIMENTS for v in VARS]
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_one, *j): j for j in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
                print(f"[{done}/{len(jobs)}] {'.'.join(futs[f])}", flush=True)
            except Exception as e:
                print(f"[{done}/{len(jobs)}] FAILED {'.'.join(futs[f])}: {e}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
