"""Does less pumping and more recharge nearby raise water levels? Direction only, on wells no earlier test used.

The rule and pass mark are in DESIGN_NOTES.md, "Groundwater, direction only", written before the run. WORKDIR is the
folder that rule_tests.groundwater_rerun made, which holds pumping and recharge for each year and square to 2024.
    python -m rule_tests.groundwater_direction check WORKDIR    show the well records only
    python -m rule_tests.groundwater_direction run WORKDIR      score it
"""

import json
import sys
from pathlib import Path

import flopy
import numpy as np
import pandas as pd

from rule_tests.groundwater_rerun import CELL, FT3, RAW, cell

STARTS = (1960, 1970, 1980, 1990, 2000, 2010)  # the last year of each "before"
RECOVERY = 0.048
NEAR_RIVER = 2.0  # miles
CLEAR = 2.0  # feet
PASS = 0.67


def sites() -> pd.DataFrame:
    s = pd.read_excel(RAW / "gwsi/Data_Tables/GWSI_SITES.xlsx",
                      usecols=["SITE_WELL_SITE_ID", "SITE_LATITUDE_DECIMAL", "SITE_LONGIT_DECIMAL"])
    s.columns = ["id", "lat", "lon"]
    s["lon"] = -s.lon.abs()
    s = s[s.lat.between(31.5, 32.75) & s.lon.between(-111.6, -110.5)]
    if s.id.duplicated().any():
        raise ValueError("a site is listed twice")
    return s.set_index("id")


def river_miles(s: pd.DataFrame) -> np.ndarray:
    shapes = json.load(open(RAW / "nhd_santacruz_rillito.geojson"))["features"]
    points = []
    for f in shapes:
        g = f["geometry"]
        for line in g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]:
            xy = np.array(line)[:, :2]
            for a, b in zip(xy[:-1], xy[1:], strict=True):
                points.append(a + (b - a) * np.linspace(0, 1, 2 + int(np.hypot(*(b - a)) / .002))[:, None])
    p = np.concatenate(points)
    x, y = 69.17 * np.cos(np.radians(32.2)), 68.9
    return np.array([np.hypot((p[:, 0] - a) * x, (p[:, 1] - b) * y).min() for a, b in zip(s.lon, s.lat, strict=True)])


def load(work: Path):
    m = flopy.modflow.Modflow.load("tuc4010.nam", model_ws=str(work), version="mfnwt", check=False,
                                   load_only=["DIS", "BAS6", "WEL", "RCH"])
    active = m.bas6.ibound.array.max(0) > 0
    pumped, recharged = [], []
    for p in range(m.nper):
        q, z = np.zeros(active.shape), m.wel.stress_period_data[p]
        np.add.at(q, (z["i"], z["j"]), -z["flux"])
        pumped.append(q * 365.25 / FT3)
        recharged.append(m.rch.rech[p].array * CELL * active * 365.25 / FT3)
    if m.nper != 85:
        raise ValueError(f"expected 1940 to 2024, got {m.nper} years")
    return active, np.array(pumped), np.array(recharged)


def readings(s: pd.DataFrame, show: bool) -> pd.DataFrame:
    v = pd.read_excel(RAW / "gwsi/Data_Tables/GWSI_WW_LEVELS.xlsx", usecols=[0, 2, 3, 7])
    v.columns = ["id", "date", "depth", "remark"]
    v = v[v.id.isin(s.index)].copy()
    v["date"] = pd.to_datetime(v.date, errors="coerce")
    v["group"] = np.where(s.near.reindex(v.id), "near river", "farther")
    blank = v.depth.isna()
    steps = {"rows": v.groupby("group").size(), "wells": v.groupby("group").id.nunique(),
             "blank depth": blank.groupby(v.group).sum(),
             "blank with no remark": (blank & v.remark.isna()).groupby(v.group).sum(),
             "depth with a remark": (~blank & v.remark.notna()).groupby(v.group).sum(),
             "zero or less": (v.depth <= 0).groupby(v.group).sum(), "no date": v.date.isna().groupby(v.group).sum()}
    v = v[~blank & v.remark.isna() & (v.depth > 0) & v.date.notna()]
    same = v.duplicated(["id", "date", "depth"])
    steps["exact repeats"] = same.groupby(v.group).sum()
    v = v[~same].sort_values(["id", "date"])
    g = v.groupby(["id", "date"]).depth
    wide = g.transform("max") - g.transform("min") > 5
    steps["same day, over 5 ft apart"] = wide.groupby(v.group).sum()
    v = v[~wide]
    back, ahead = v.depth - v.groupby("id").depth.shift(1), v.depth - v.groupby("id").depth.shift(-1)
    spike = (back.abs() > 25) & (ahead.abs() > 25) & (back * ahead > 0)
    steps["spikes over 25 ft"] = spike.groupby(v.group).sum()
    many = spike.groupby(v.id).agg(["sum", "size"])
    mixed = many[(many["sum"] >= 3) & (many["sum"] > 0.1 * many["size"])].index
    steps["wells with many spikes, dropped"] = pd.Series(s.near.loc[mixed].map({True: "near river", False: "farther"})
                                                         .value_counts(), dtype=float)
    v = v[~spike & ~v.id.isin(mixed)].copy()
    steps["rows kept"] = v.groupby("group").size()
    steps["wells kept"] = v.groupby("group").id.nunique()
    if show:
        print(pd.DataFrame(steps).T.fillna(0).astype(int).to_string())
    when = v.date.dt.year + (v.date.dt.dayofyear - 1) / 365.25 + 0.25
    v["winter"] = when.astype(int)
    return v[when % 1 < 0.5].groupby(["id", "winter"]).depth.median().unstack()


def change(levels: pd.DataFrame, first: int, last: int) -> pd.Series:
    """Feet of rise between two winters, each taken from the nearest winter within a year."""
    def at(y: int) -> pd.Series:
        out = levels[y]
        for other in (y - 1, y + 1):
            if other in levels:
                out = out.fillna(levels[other])
        return out
    return (at(first) - at(last)).dropna()


def cases(s: pd.DataFrame, levels: pd.DataFrame, active: np.ndarray, pumped: np.ndarray, recharged: np.ndarray):
    rows, cols = np.mgrid[0:active.shape[0], 0:active.shape[1]]
    added = {}
    for i, r, c in zip(s.index, s.r, s.c, strict=True):
        near = (np.hypot(rows - r, cols - c) * .5 <= 1) & active
        added[i] = (recharged[:, near].sum(1) - pumped[:, near].sum(1)) / max(near.sum(), 1)
    out = []
    for start in STARTS:
        seen, before = change(levels, start + 1, start + 11), change(levels, start - 4, start + 1)
        for (square, near), ids in s.loc[s.index.intersection(seen.index)].groupby(["square", "near"]).groups.items():
            water = np.mean([added[i] for i in ids], 0)
            usual, level = water[start - 4 - 1940:start + 1 - 1940].mean(), 0.0
            for year in range(start + 1, start + 11):
                level = level * (1 - RECOVERY) + water[year - 1940] - usual
            old = before.reindex(ids).dropna()
            out.append((square, near, start, len(ids), seen[ids].median(), level, old.median() if len(old) else np.nan))
    return pd.DataFrame(out, columns=["square", "near", "start", "wells", "seen", "rule", "before"])


def right(guess: pd.Series, seen: pd.Series) -> pd.Series:
    return pd.Series(np.where(guess == 0, .5, np.sign(guess) == np.sign(seen)), index=seen.index, dtype=float)


def balanced(d: pd.DataFrame, column: str) -> float:
    score = right(d[column], d.seen)
    return float((score[d.seen > 0].mean() + score[d.seen < 0].mean()) / 2)


def resampled(d: pd.DataFrame, what) -> np.ndarray:
    groups, rng = [g for _, g in d.groupby("square")], np.random.default_rng(0)
    draws = [what(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))], ignore_index=True))
             for _ in range(1000)]
    return np.nanpercentile(draws, [2.5, 97.5])


def main(mode: str, work: Path) -> None:
    active, pumped, recharged = load(work)
    s = sites()
    s = s[~s.index.isin(pd.read_csv(RAW / "gwsi/wells_near_city_pumping.csv").well)].copy()
    s["r"], s["c"] = (np.asarray(v) for v in cell(s.lon, s.lat))
    s = s[s.r.between(0, active.shape[0] - 1) & s.c.between(0, active.shape[1] - 1)]
    s = s[active[s.r, s.c]].copy()
    s["near"], s["square"] = river_miles(s) <= NEAR_RIVER, s.r // 4 * 1000 + s.c // 4
    print("unused wells inside the state model's area", len(s), "near the river", int(s.near.sum()))
    levels = readings(s, show=True)
    d = cases(s, levels, active, pumped, recharged)
    print("cases by start and group\n", d.groupby(["near", "start"]).agg(squares=("square", "size"), wells=("wells", "sum"),
                                                                        with_before=("before", "count")).to_string())
    if mode == "check":
        return
    for near, name in ((True, "NEAR THE RIVER (decides)"), (False, "farther away (shown only)")):
        g = d[d.near == near]
        clear = g[g.seen.abs() >= CLEAR]
        both = clear.dropna(subset=["before"])
        score, span = balanced(clear, "rule"), resampled(clear, lambda q: balanced(q, "rule"))
        lead = balanced(both, "rule") - balanced(both, "before")
        lead_span = resampled(both, lambda q: balanced(q, "rule") - balanced(q, "before"))
        ok = right(clear.rule, clear.seen)
        print(f"\n{name}: {len(clear)} cases in {clear.square.nunique()} squares, {len(g) - len(clear)} under "
              f"{CLEAR:.0f} ft left out, rose {(clear.seen > 0).sum()}, fell {(clear.seen < 0).sum()}, rule exactly zero "
              f"{(clear.rule == 0).sum()}")
        print(f"  right when it rose {ok[clear.seen > 0].mean():.0%}, when it fell {ok[clear.seen < 0].mean():.0%}, "
              f"score {score:.0%} ({span[0]:.0%} to {span[1]:.0%})")
        print(f"  last five years' direction {balanced(both, 'before'):.0%} on {len(both)} cases, rule {lead:+.0%} "
              f"({lead_span[0]:+.0%} to {lead_span[1]:+.0%})")
        print("  by start:", {int(y): f"{right(q.rule, q.seen).mean():.0%} of {len(q)}, rose {(q.seen > 0).sum()}"
                              for y, q in clear.groupby("start")})
        print("  ", "PASS" if score >= PASS and span[0] > .5 and lead_span[0] > 0 else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
