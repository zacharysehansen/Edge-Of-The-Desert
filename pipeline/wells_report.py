"""Wells at risk: the registry wells the engine counts (ticket 13).

Run with  python -m pipeline.wells_report  (after pipeline.wells55 has
downloaded the registry and engine_data_report has run). Follows the rule in
the methodology, "Wells at risk, fixed before building". Writes
engine/wells_data.json and publication/generated/wells_numbers.tex.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import budget as B, diagnosis_report as dr, wells55
from pipeline.paths import GENERATED

BASE_YEARS = (2020, 2024)
NEAREST = 3
PUMPING_GROUPS = ("EXEMPT", "NON-EXEMPT")
OUT = Path(__file__).resolve().parent.parent / "engine" / "wells_data.json"
_LAT0 = 32.2
_MX, _MY = 111_320.0 * math.cos(math.radians(_LAT0)), 110_574.0


def measured_start() -> pd.DataFrame:
    """Median depth to water per measured well over 2020 to 2024, the zone reference's wells."""
    wells, _ = dr.well_table()
    w = wells[wells.in_grid & wells.year.between(*BASE_YEARS) & wells.zone.isin(B.ZONES)]
    return w.groupby(["zone", "site"]).agg(lon=("lon", "first"), lat=("lat", "first"),
                                           dtw_ft=("dtw_ft", "median")).reset_index()


def start_depth(reg: pd.DataFrame, meas: pd.DataFrame, k: int = NEAREST) -> np.ndarray:
    """Median over the k nearest measured wells in the same zone."""
    out = np.full(len(reg), np.nan)
    for z in B.ZONES:
        r = reg.zone.values == z
        m = meas[meas.zone == z]
        if not r.any() or m.empty:
            continue
        dx = (reg.lon.values[r, None] - m.lon.values[None]) * _MX
        dy = (reg.lat.values[r, None] - m.lat.values[None]) * _MY
        idx = np.argsort(np.hypot(dx, dy), axis=1)[:, :k]
        out[r] = np.median(m.dtw_ft.values[idx], axis=1)
    return out


def counted_from(reg: pd.DataFrame) -> pd.Series:
    """Installed, else approved, else applied for; missing means always counted."""
    d = reg.installed.fillna(reg.approved).fillna(reg.application_date)
    return d.dt.year


def build() -> tuple[dict, dict]:
    reg = wells55.load()
    inz = reg[reg.zone.isin(B.ZONES)]
    pump = inz[inz.well_type_group.isin(PUMPING_GROUPS) & (inz.well_cancelled != "Y")].copy()
    has_depth = pump.well_depth.fillna(0) > 0
    meas = measured_start()
    pump["start_dtw_ft"] = start_depth(pump, meas)
    pump["from_year"] = counted_from(pump)
    dry = has_depth & (pump.well_depth <= pump.start_dtw_ft)
    keep = pump[has_depth & ~dry]
    wells = {z: {"depth_ft": keep.well_depth[keep.zone == z].astype(float).tolist(),
                 "start_dtw_ft": keep.start_dtw_ft[keep.zone == z].round(1).tolist(),
                 "from_year": [None if pd.isna(y) else int(y) for y in keep.from_year[keep.zone == z]]}
             for z in B.ZONES}
    stats = {}
    for z in B.ZONES:
        pz = pump.zone == z
        stats[z] = {"registry": int((inz.zone == z).sum()), "pumping": int(pz.sum()),
                    "no_depth": int((pz & ~has_depth).sum()), "dry_at_start": int((pz & dry).sum()),
                    "counted": int((keep.zone == z).sum()),
                    "no_date": int((keep.zone == z).sum() - keep.from_year[keep.zone == z].notna().sum()),
                    "measured": int((meas.zone == z).sum()),
                    "median_depth": float(keep.well_depth[keep.zone == z].median()),
                    "median_start": float(keep.start_dtw_ft[keep.zone == z].median())}
    data = {"source": "pipeline/wells_report.py", "registry_item": wells55.ITEM,
            "rule": "at risk when depth to water >= reported well depth (methodology, Wells at risk)",
            "share_headline": 0.10, "wells": wells, "stats": stats}
    return data, stats


def main():
    data, stats = build()
    OUT.write_text(json.dumps(data))
    tag = {"recharge": "Recharge", "urban": "Urban", "river": "River"}

    def mac(n, v):
        return f"\\newcommand{{\\Wells{n}}}{{{v}}}\n"

    o = "% Written by pipeline/wells_report.py. Do not edit.\n"
    o += mac("Nearest", NEAREST)
    tot = {k: sum(s[k] for s in stats.values()) for k in ("registry", "pumping", "no_depth", "dry_at_start", "counted")}
    o += mac("RegistryAll", f"{tot['registry']:,}")
    o += mac("PumpingAll", f"{tot['pumping']:,}")
    o += mac("NoDepthAll", f"{tot['no_depth']:,}")
    o += mac("NoDepthPct", f"{100 * tot['no_depth'] / tot['pumping']:.0f}")
    o += mac("DryStartAll", f"{tot['dry_at_start']:,}")
    o += mac("CountedAll", f"{tot['counted']:,}")
    for z, s in stats.items():
        for k, v in s.items():
            name = "".join(w.capitalize() for w in k.split("_"))
            o += mac(f"{tag[z]}{name}", f"{v:,.0f}")
    (GENERATED / "wells_numbers.tex").write_text(o)
    print(pd.DataFrame(stats).T)


if __name__ == "__main__":
    main()
