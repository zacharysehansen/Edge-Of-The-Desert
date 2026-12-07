"""Pumping, recharge and specific yield per zone from ADWR's Tucson model (ticket 02).

Source: ADWR's Tucson AMA regional groundwater flow model, 1940 to 2010 update
(Modeling Report No. 24), MODFLOW-NWT input files. One stress period per year,
1940 steady state then 1941 to 2010. Grid 130 rows by 100 columns of 2640 ft
cells, origin (lower left) at X = 1488661.47638, Y = 11494611.8537 ft in UTM
zone 12, NAD83 (HARN), no rotation (report Table 4).

Pumping comes from the well package. Each row carries a sector tag, grouped
here as SECTORS. Positive rows (tag UF) are specified underflow from Altar and
Falcon Valleys, kept apart as inflow.

The recharge package holds one lumped array per year, so recharge types are
separated by cell, using only the model's own arrays:
- mountain_front: cells with the same positive recharge every year. The
  report says mountain front recharge is held constant (27,775 AF/yr); cells
  that also take other recharge are not constant and fall in the other classes.
- channel: cells whose 1983 recharge is more than twice their median, which
  marks recharge driven by streamflow (the October 1983 flood). Channel
  recharge includes effluent and channel recharge projects where these share
  cells with a stream.
- effluent_reach: channel cells on the Santa Cruz north of the Roger Road
  treatment plant (EFFLUENT_REACH_LAT), where effluent dominates channel
  recharge after the 1970s. Kept apart so effluent can be treated as managed.
- incidental: every other cell with recharge, which is agricultural and turf
  return flow, underground storage facilities and other incidental recharge.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import zones

NROW, NCOL, CELL_FT = 130, 100, 2640.0
X0_FT, Y0_FT = 1488661.47638, 11494611.8537
UTM_FT = "+proj=utm +zone=12 +ellps=GRS80 +units=us-ft"
FIRST_YEAR = 1940
FT3_PER_AF = 43560.0
FLOOD_YEAR = 1983
EFFLUENT_REACH_LAT = 32.28  # Roger Road treatment plant outfall
REPORT_MOUNTAIN_FRONT_AF = 27775

SECTORS = {
    "MU": "municipal", "MR": "municipal_recovery", "AG": "agriculture", "IM": "mining",
    "ID": "industrial_other", "TF": "industrial_other", "SG": "industrial_other",
    "DW": "industrial_other", "HT": "industrial_other", "PQ": "industrial_other",
    "XX": "industrial_other",
}


def cell_lonlat():
    import pyproj

    x = X0_FT + (np.arange(NCOL) + 0.5) * CELL_FT
    y = Y0_FT + (NROW - 1 - np.arange(NROW) + 0.5) * CELL_FT
    xx, yy = np.meshgrid(x, y)
    t = pyproj.Transformer.from_crs(UTM_FT, "EPSG:4326", always_xy=True)
    return t.transform(xx, yy)


def cell_zones(zs: dict | None = None) -> np.ndarray:
    lon, lat = cell_lonlat()
    return zones.assign(lon.ravel(), lat.ravel(), zs or zones.load()).reshape(NROW, NCOL)


def load_model(input_dir: Path):
    import warnings

    import flopy

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return flopy.modflow.Modflow.load(
            "tuc4010.nam", model_ws=str(input_dir), version="mfnwt",
            load_only=["dis", "bas6", "rch", "upw"], check=False, verbose=False)


def recharge_af(m) -> np.ndarray:
    """Recharge per cell per year in acre feet, shape (years, rows, cols)."""
    perlen = m.dis.perlen.array
    return np.array([m.rch.rech[k].array * CELL_FT**2 * perlen[k] / FT3_PER_AF
                     for k in range(m.dis.nper)])


def classify_recharge(rch: np.ndarray) -> np.ndarray:
    """Recharge class per cell ('' where a cell never receives recharge)."""
    pos = rch.max(0) > 0
    # annual volumes differ by 366/365 in leap years, so constant means within 0.5%
    const = pos & np.all(np.isclose(rch, rch[0], rtol=0.005), axis=0)
    med = np.median(rch, axis=0)
    flood = pos & ~const & (rch[FLOOD_YEAR - FIRST_YEAR] > 2 * np.maximum(med, 1e-9))
    out = np.full(rch.shape[1:], "", dtype=object)
    out[pos] = "incidental"
    out[flood] = "channel"
    out[const] = "mountain_front"
    return out


def mark_effluent_reach(cls: np.ndarray, zone: np.ndarray, lat: np.ndarray) -> np.ndarray:
    cls = cls.copy()
    cls[(cls == "channel") & (zone == "river") & (lat > EFFLUENT_REACH_LAT)] = "effluent_reach"
    return cls


def read_wells(wel_file: Path) -> pd.DataFrame:
    """Every well row: year, row, col (zero based), sector tag, acre feet (+ in, - out)."""
    rows, year = [], None
    # year from the period number: the 2007 header lacks the dash before its year
    head = re.compile(r"\s*\d+\s+.*Stress Period\s+(\d+)")
    for line in Path(wel_file).read_text(errors="replace").splitlines():
        m = head.match(line)
        if m:
            year = FIRST_YEAR - 1 + int(m.group(1))
            continue
        t = line.split()
        if year and len(t) >= 4 and t[0].isdigit() and t[1].isdigit() and t[2].isdigit():
            rows.append((year, int(t[1]) - 1, int(t[2]) - 1, t[4] if len(t) > 4 else "", float(t[3])))
    w = pd.DataFrame(rows, columns=["year", "row", "col", "tag", "ft3_per_day"])
    days = np.where(w.year % 4 == 0, 366, 365)
    w["af"] = w.ft3_per_day * days / FT3_PER_AF
    return w


def specific_yield(m, zone: np.ndarray) -> pd.DataFrame:
    """Specific yield of the uppermost active layer, summarised per zone."""
    ib = m.bas6.ibound.array > 0
    sy = m.upw.sy.array
    top = np.argmax(ib, axis=0)
    act = ib.any(axis=0)
    cell_sy = np.take_along_axis(sy, top[None], axis=0)[0]
    rows = []
    for z in zones.ZONES:
        v = cell_sy[act & (zone == z)]
        rows.append({"zone": z, "cells": v.size, "mean": v.mean(), "median": np.median(v),
                     "p10": np.quantile(v, 0.1), "p90": np.quantile(v, 0.9),
                     "min": v.min(), "max": v.max()})
    return pd.DataFrame(rows)


def stresses(rch: np.ndarray, cls: np.ndarray, zone: np.ndarray, wells: pd.DataFrame,
             active: np.ndarray) -> pd.DataFrame:
    """Long table: year, zone ('' = model area outside the three zones), term, acre feet.

    Recharge is counted on active columns only, as MODFLOW drops the rest.
    """
    years = FIRST_YEAR + np.arange(rch.shape[0])
    out = []
    zlist = list(zones.ZONES) + [""]
    for c in ("mountain_front", "channel", "effluent_reach", "incidental"):
        for z in zlist:
            mask = (cls == c) & (zone == z) & active
            out.append(pd.DataFrame({"year": years, "zone": z, "term": f"recharge_{c}",
                                     "af": rch[:, mask].sum(axis=1)}))
    w = wells.assign(zone=zone[wells.row, wells.col])
    w["term"] = np.where(w.af > 0, "underflow_in",
                         "pumping_" + w.tag.map(SECTORS).fillna("industrial_other"))
    w["af"] = w.af.abs()
    g = w.groupby(["year", "zone", "term"], as_index=False).af.sum()
    full = pd.concat(out + [g], ignore_index=True)
    return full.pivot_table(index=["year", "zone"], columns="term", values="af",
                            fill_value=0.0).stack().rename("af").reset_index()


def listing_budget(lst_file: Path) -> pd.DataFrame:
    """Annual model budget (acre feet) from cumulative volumes in the MODFLOW listing."""
    text = Path(lst_file).read_text(errors="replace")
    parts = re.split(r"VOLUMETRIC BUDGET FOR ENTIRE MODEL AT END OF TIME STEP\s+\d+, "
                     r"STRESS PERIOD\s+(\d+)", text)
    cum = {}
    for i in range(1, len(parts), 2):
        b = parts[i + 1].split("PERCENT DISCREPANCY")[0]
        sides = b.split("OUT:")
        pat = re.compile(r"^\s+([A-Z ]+?) =\s*([-\d.E+]+)\s", re.M)
        d = {f"in_{k.strip()}": float(v) for k, v in pat.findall(sides[0])}
        d |= {f"out_{k.strip()}": float(v) for k, v in pat.findall(sides[-1])}
        cum[int(parts[i])] = d
    df = pd.DataFrame.from_dict(cum, orient="index").sort_index()
    ann = df.diff()
    ann.iloc[0] = df.iloc[0]
    ann.index = FIRST_YEAR - 1 + ann.index
    ann.columns = [c.lower().replace(" ", "_") for c in ann.columns]
    return (ann / FT3_PER_AF).rename_axis("year").reset_index()


def appendix_d(txt_file: Path) -> pd.DataFrame:
    """Report Table D-1 (published simulated budget, acre feet per year)."""
    rows = []
    for line in Path(txt_file).read_text(errors="replace").splitlines():
        t = line.split()
        if len(t) == 12 and t[0].isdigit() and t[1].isdigit() and 1940 <= int(t[1]) <= 2010:
            # a few cells print as "10,27-" in the PDF text; treat them as missing
            v = [np.nan if x.endswith("-") and len(x) > 1 and x[-2].isdigit() and not x.startswith("-")
                 else float(x.replace(",", "")) for x in t[2:]]
            rows.append([int(t[1])] + v)
    cols = ["year", "recharge", "pumpage_in", "chd_in", "total_in", "chd_out", "pumpage_out",
            "et", "total_out", "storage_change", "cumulative_storage_change"]
    return pd.DataFrame(rows, columns=cols)


# --- Ticket 06: simulated heads, flows between zones, facility cells ---------

HEAD_FILE = "gmres_4010.hds"  # formatted (20f7.1), every fifth year 1940 to 2010
AF_PER_FT3_DAY = 365.25 / FT3_PER_AF  # ft3/day to acre feet per year
ZONES_AND_OUTSIDE = list(zones.ZONES) + [""]


def read_formatted_heads(path: Path) -> dict[int, np.ndarray]:
    """Heads by model year, shape (layers, rows, cols); inactive cells are 0 or -999."""
    lines = Path(path).read_text().split("\n")
    out: dict[int, list] = {}
    i = 0
    while i < len(lines):
        p = lines[i].split()
        if "HEAD" in p:
            kper, lay = int(p[1]), int(p[7])
            vals: list[float] = []
            i += 1
            while len(vals) < NROW * NCOL:
                s = lines[i].rstrip()
                vals += [float(s[k:k + 7]) for k in range(0, len(s), 7)]
                i += 1
            out.setdefault(FIRST_YEAR + kper - 1, {})[lay] = np.array(vals).reshape(NROW, NCOL)
        else:
            i += 1
    return {y: np.stack([d[k] for k in sorted(d)]) for y, d in out.items()}


def _wet(h, ibound, botm):
    return (ibound > 0) & (h > -900) & (h != 0) & (h > botm)


def zone_heads(heads: dict, zone: np.ndarray, ibound, botm) -> pd.DataFrame:
    """Mean head of the uppermost wet layer per zone ('' = rest of the model)."""
    rows = []
    for y, h in heads.items():
        wet = _wet(h, ibound, botm)
        top = np.take_along_axis(h, np.argmax(wet, axis=0)[None], 0)[0]
        for z in ZONES_AND_OUTSIDE:
            m = wet.any(axis=0) & (zone == z)
            rows.append({"year": y, "zone": z, "head_ft": top[m].mean()})
    return pd.DataFrame(rows)


def interzone_flows(heads: dict, zone: np.ndarray, ibound, top, botm, hk) -> pd.DataFrame:
    """Darcy flow between zones from simulated heads, acre feet per year.

    For each pair of side by side cells in different zones and the same layer,
    flow = harmonic mean transmissivity x head difference (cells are square,
    so width over length is 1). Transmissivity = horizontal K x saturated
    thickness. The model ships no cell by cell flow file, so this rebuilds the
    flows from heads; it ignores the upstream weighting MODFLOW-NWT applies to
    convertible layers. Rows are ordered so that from < to ('' last), and a
    positive value is flow from 'from' to 'to'.
    """
    tops = np.concatenate([top[None], botm[:-1]])
    order = {z: i for i, z in enumerate(ZONES_AND_OUTSIDE)}
    rows = []
    for y, h in heads.items():
        tot: dict = {}
        for k in range(h.shape[0]):
            wet = _wet(h[k], ibound[k], botm[k])
            sat = np.clip(np.minimum(h[k], tops[k]) - botm[k], 0, None)
            T = np.where(wet, hk[k] * sat, 0.0)
            for a, b in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                         ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
                Ta, Tb = T[a], T[b]
                ok = (Ta > 0) & (Tb > 0) & (zone[a] != zone[b])
                th = 2 * Ta[ok] * Tb[ok] / (Ta[ok] + Tb[ok])
                q = th * (h[k][a][ok] - h[k][b][ok]) * AF_PER_FT3_DAY
                for za, zb, v in zip(zone[a][ok], zone[b][ok], q):
                    if order[za] > order[zb]:
                        za, zb, v = zb, za, -v
                    tot[(za, zb)] = tot.get((za, zb), 0.0) + v
        rows += [{"year": y, "from": a, "to": b, "af": v} for (a, b), v in tot.items()]
    return pd.DataFrame(rows).sort_values(["from", "to", "year"]).reset_index(drop=True)


def facility_cells(features: list, managed_words=("MANAGED", "HERITAGE")) -> pd.DataFrame:
    """Model cells that overlap a recharge facility outline.

    Recharge basins are often smaller than a half mile cell, so a cell counts
    when its square overlaps the outline at all. Returns row, col, facility
    name and whether it is a constructed facility (basins or wells). Managed
    facilities, where effluent soaks into the river channel itself, are flagged
    so they can stay in the channel terms.
    """
    import pyproj
    import shapely
    from shapely.geometry import box, shape

    tr = pyproj.Transformer.from_crs("EPSG:4326", UTM_FT, always_xy=True)
    rows = []
    for f in features:
        name = f["properties"]["NAME"]
        g = shapely.transform(shape(f["geometry"]),
                              lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        x0, y0, x1, y1 = g.bounds
        c0, c1 = int((x0 - X0_FT) // CELL_FT), int((x1 - X0_FT) // CELL_FT)
        r0, r1 = NROW - 1 - int((y1 - Y0_FT) // CELL_FT), NROW - 1 - int((y0 - Y0_FT) // CELL_FT)
        for r in range(max(r0, 0), min(r1, NROW - 1) + 1):
            for c in range(max(c0, 0), min(c1, NCOL - 1) + 1):
                cx0 = X0_FT + c * CELL_FT
                cy0 = Y0_FT + (NROW - 1 - r) * CELL_FT
                if g.intersects(box(cx0, cy0, cx0 + CELL_FT, cy0 + CELL_FT)):
                    rows.append({"row": r, "col": c, "name": name,
                                 "constructed": not any(w in name.upper() for w in managed_words)})
    return pd.DataFrame(rows).drop_duplicates(["row", "col"])


def link_response(heads: dict, years, zone, ibound, top, botm, hk, near_cells=10) -> dict:
    """Flow response k (acre feet a year per foot) for each pair of zones.

    k = sum over shared cell faces of harmonic mean transmissivity x cell
    width, divided by the distance between the two zones' centers, averaged
    over the given years' heads. For a link to the rest of the model ('') the
    second center is that of the rest within near_cells cells of the zone.
    """
    from scipy.ndimage import binary_dilation

    active = (ibound > 0).any(axis=0)
    rr, cc = np.indices(zone.shape)
    xy = np.stack([cc * CELL_FT, -rr * CELL_FT])
    tops = np.concatenate([top[None], botm[:-1]])
    order = {z: i for i, z in enumerate(ZONES_AND_OUTSIDE)}
    sums: dict = {}
    for y in years:
        h = heads[y]
        tot: dict = {}
        for k in range(h.shape[0]):
            wet = _wet(h[k], ibound[k], botm[k])
            T = np.where(wet, hk[k] * np.clip(np.minimum(h[k], tops[k]) - botm[k], 0, None), 0.0)
            for a, b in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                         ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
                Ta, Tb = T[a], T[b]
                ok = (Ta > 0) & (Tb > 0) & (zone[a] != zone[b])
                th = 2 * Ta[ok] * Tb[ok] / (Ta[ok] + Tb[ok])
                for za, zb, v in zip(zone[a][ok], zone[b][ok], th):
                    if order[za] > order[zb]:
                        za, zb = zb, za
                    tot[(za, zb)] = tot.get((za, zb), 0.0) + v
        for key, v in tot.items():
            sums.setdefault(key, []).append(v)

    def center(mask):
        return xy[:, mask].mean(axis=1)

    out = {}
    for (a, b), v in sums.items():
        ca = center(active & (zone == a))
        if b:
            cb = center(active & (zone == b))
        else:
            cb = center(binary_dilation(zone == a, iterations=near_cells) & (zone == "") & active)
        dist = float(np.hypot(*(ca - cb)))
        out[(a, b)] = float(np.mean(v)) * CELL_FT / dist * AF_PER_FT3_DAY
    return out
