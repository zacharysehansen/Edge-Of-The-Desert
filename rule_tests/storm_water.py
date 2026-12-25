"""Does storm water follow the season's rain, with one power for all gages? Built on seasons to 2004, checked after.

Pass mark, set before the run: error smaller than each gage's own average, 95 percent range above zero.
    python -m rule_tests.storm_water
"""

from pathlib import Path

import numpy as np
import pandas as pd

GAGES = Path("data/raw/v5/usgs_streamflow")
FILES = ("dv.rdb", "dv_wy2013_2024.rdb", "tucson_small_gages_dv.rdb")
NOT_USED = {"09486500", "09486520",  # carry wastewater
            "09483000", "09486300"}  # closed by 1990
INTO_THE_RIVER = {"09482500": "Santa Cruz at Tucson", "09486055": "Rillito at La Cholla", "09486350": "Canada del Oro"}
ACRE_FEET = 1.98347  # a day of one cubic foot per second
MONTHS = {"summer": 4, "winter": 8}
LAST_YEAR_BUILT = 2004


def flows() -> pd.DataFrame:
    """Daily flow by gage. A gage can have two value columns, and either can be blank."""
    found: dict[tuple[str, str], float] = {}
    for name in FILES:
        columns: list[int] = []
        for line in (GAGES / name).read_text().splitlines():
            cells = line.split("\t")
            if cells[0] == "agency_cd":
                columns = [i for i, h in enumerate(cells) if h.endswith("_00060_00003")]
            elif cells[0] == "USGS":
                for i in columns:
                    value = cells[i] if i < len(cells) else ""
                    if value.replace(".", "", 1).isdigit():
                        found.setdefault((cells[1], cells[2]), float(value))
    d = pd.DataFrame([(g, day, q) for (g, day), q in found.items()], columns=["gage", "day", "flow"])
    d["day"] = pd.to_datetime(d.day)
    return season(d, d.day.dt.year, d.day.dt.month)


def season(d: pd.DataFrame, year: pd.Series, month: pd.Series) -> pd.DataFrame:
    """Summer is June to September. Winter is October to May, named by its later year."""
    return d.assign(season=np.where(month.between(6, 9), "summer", "winter"), year=year + (month >= 10))


def fit(rain: np.ndarray, flow: np.ndarray) -> np.ndarray:
    b, x = np.zeros(2), np.column_stack([np.ones(len(rain)), rain])
    for _ in range(60):
        m = np.exp(np.clip(x @ b, -15, 8))
        b += np.clip(np.linalg.solve((x * m[:, None]).T @ x, x.T @ (flow - m)), -1, 1)
    return b


def main() -> None:
    d = flows()
    g = d[~d.gage.isin(NOT_USED)].groupby(["gage", "season", "year"]).flow.agg(["sum", "size"]).reset_index()
    whole = g["size"] >= g.season.map({"summer": 120, "winter": 240})
    print("seasons", len(g), "left out as incomplete", int((~whole).sum()))
    g = g[whole]
    p = pd.read_csv("data/raw/v5/prism_zone_monthly.csv")
    if p.ppt.isna().any() or p.duplicated(["zone", "year", "month"]).any():
        raise ValueError("blank or repeated month of rain")
    p = season(p, p.year, p.month).groupby(["zone", "season", "year"]).ppt.agg(["sum", "size"]).reset_index()
    p = p[p["size"] == p.season.map(MONTHS)].rename(columns={"sum": "rain"}).drop(columns="size")
    rng = np.random.default_rng(0)
    for zone in ("recharge", "urban"):
        for name in MONTHS:
            x = g[g.season == name].merge(p[(p.zone == zone) & (p.season == name)][["year", "rain"]], on="year")
            early = x.year <= LAST_YEAR_BUILT
            usual = x[early].groupby("gage")["sum"].agg(["mean", "size"])
            later = x[~early].groupby("gage").size().reindex(usual.index, fill_value=0)
            usual = usual[(usual["size"] >= 8) & (usual["mean"] > 0) & (later >= 8)]
            x = x[x.gage.isin(usual.index)].copy()
            x["flow"] = x["sum"] / x.gage.map(usual["mean"])
            a, b = x[x.year <= LAST_YEAR_BUILT], x[x.year > LAST_YEAR_BUILT]
            level = a.drop_duplicates("year").rain.mean()
            rule = fit(np.log(a.rain / level).to_numpy(), a.flow.to_numpy())
            guess = np.exp(rule[0] + rule[1] * np.log(b.rain / level))
            miss = pd.DataFrame({"year": b.year, "rule": (np.sqrt(guess) - np.sqrt(b.flow)) ** 2,
                                 "average": (1 - np.sqrt(b.flow)) ** 2}).groupby("year").sum().to_numpy()
            draws = [1 - m[:, 0].sum() / m[:, 1].sum() for m in miss[rng.integers(0, len(miss), (3000, len(miss)))]]
            low, high = np.percentile(draws, [2.5, 97.5])
            print(f"{zone} rain, {name}: {len(usual)} gages, power {rule[1]:.2f}, error smaller by "
                  f"{1 - miss[:, 0].sum() / miss[:, 1].sum():.0%} ({low:.0%} to {high:.0%})", "PASS" if low > 0 else "FAIL")
    d["feet"] = d.flow * ACRE_FEET
    for gage, name in INTO_THE_RIVER.items():
        y = d[(d.gage == gage) & (d.year >= 1997)]
        days = y.groupby("year").day.size()
        y = y[y.year.isin(days.index[days >= 360])]
        average = (y.groupby("season").feet.sum() / y.year.nunique()).round()
        print(name, y.year.nunique(), "years, acre feet", average.to_dict())


if __name__ == "__main__":
    main()
