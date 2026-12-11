"""Storm flow of the Santa Cruz against rain (river revision).

RULE, fixed 2026-12-11 before any Congress Street flow earlier than water year
1991 was read. Most effluent enters below the Congress Street gage (09482500), so
its yearly flow is mostly storm runoff. (Not all: the Heritage outfall, from 2019,
is above it. Over 1993-2018 alone b is 1.07. Noticed after the test.) Over model years 1993 to 2024:
  log(flow) = c + b x log(summer rain, May to October, PRISM river zone)
Winter rain was tried and dropped, because its sign came out wrong.

Sealed test, read once: the gage's complete model years before 1991, b from
1993-2024, c from the sealed years (the channel and city differ, so only the
response to rain is tested). It passes if the error (rms, log) of the yearly
change is below that of "no change", and the error of the level is below that
of the sealed years' own mean.

    python -I pipeline/storm_flow.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/v5/usgs_streamflow"


def flow(start, end, path):
    if not path.exists():
        r = requests.get("https://waterservices.usgs.gov/nwis/dv/", timeout=300, params={
            "format": "rdb", "sites": "09482500", "startDT": start, "endDT": end,
            "parameterCd": "00060", "statCd": "00003"})
        r.raise_for_status()
        path.write_text(r.text)
    rows, hdr = [], []
    for line in path.read_text().splitlines():
        c = line.split("\t")
        if c[0] == "agency_cd":
            hdr = c
        elif c[0] == "USGS":
            q = [c[i] for i, h in enumerate(hdr) if h.endswith("_00003") and i < len(c) and c[i]]
            try:
                rows.append((c[2], float(q[-1])))
            except (ValueError, IndexError):
                pass
    d = pd.DataFrame(rows, columns=["t", "cfs"])
    d["t"] = pd.to_datetime(d.t)
    d["year"] = d.t.dt.year + (d.t.dt.month >= 11)
    g = d.groupby("year").cfs.agg(["sum", "size"])
    return (g["sum"] * 1.9835)[g["size"] >= 350].rename("af")


def rain():
    p = pd.read_csv(ROOT / "data/raw/v5/prism_zone_monthly.csv")
    p = p[(p.zone == "river") & p.month.between(5, 10)]
    g = p.groupby("year").ppt.agg(["sum", "size"])
    return g["sum"][g["size"] == 6].rename("summer_mm")


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def check() -> dict:
    r = rain()
    d = pd.concat([flow("1992-11-01", "2024-10-31", RAW / "congress_dev.rdb"), r], axis=1, join="inner")
    d = d[d.index.to_series().between(1993, 2024) & (d.af > 0)]
    x, y = np.log(d.summer_mm), np.log(d.af)
    b, c = np.polyfit(x, y, 1)
    e = rms(y - b * x - c)
    print(f"fit {len(d)} years: b {b:.2f}, c {c:.2f}, r {np.corrcoef(x, y)[0, 1]:.2f}, residual {e:.2f}")
    s = pd.concat([flow("1905-11-01", "1990-10-31", RAW / "congress_sealed.rdb"), r], axis=1, join="inner")
    s = s[s.af > 0].sort_index()
    X, Y = np.log(s.summer_mm), np.log(s.af)
    P = b * (X - X.mean()) + Y.mean()
    run = np.diff(s.index) == 1
    dm, dn = rms((np.diff(Y) - np.diff(P))[run]), rms(np.diff(Y)[run])
    lm, ln = rms(Y - P), rms(Y - Y.mean())
    print(f"sealed {len(s)} years {s.index.min()}-{s.index.max()}, r {np.corrcoef(X, Y)[0, 1]:.2f}")
    print(f"yearly change {dm:.3f} vs no change {dn:.3f}: {dm < dn}\nlevel {lm:.3f} vs mean {ln:.3f}: {lm < ln}")
    print("PASS" if dm < dn and lm < ln else "FAIL")
    return {"b": b, "fit_years": len(d), "sealed_years": len(s), "first": int(s.index.min()), "last": int(s.index.max()),
            "change": dm, "change_none": dn, "level": lm, "level_mean": ln, "passes": bool(dm < dn and lm < ln)}


if __name__ == "__main__":
    check()
