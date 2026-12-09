"""ADWR's daily effluent discharge from the Ina Road and Roger Road plants.

The workbook ADWR sent on December 8, 2026 has one sheet per calendar year,
1989 to 2008. Each sheet holds two blocks, "Effluent Flows-Ina" from row 0 and
"Effluent Flows-Roger" from row 41, with day of month in column 1 and January
to December in columns 2 to 13, in million gallons a day (MGD).

Cleaning, fixed before the series was compared with anything:
- Seven cells are text with a stray space, slash or doubled point
  ("25. 4", "23.4/", "24..68"). They are read as the number they spell.
- Three days exceed 100 MGD (221.3, 256.65, 287.89), about ten times the days
  around them and several times either plant's capacity. They are read as a
  misplaced decimal point and divided by 10.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pandas as pd

BLOCKS = {"ina": 0, "roger": 41}
MGD_DAY_AF = 1e6 / 325851.43  # one MGD for one day, in acre feet
DECIMAL_SLIP_MGD = 100.0


def _number(v) -> tuple[float | None, bool]:
    """Cell value as float, and whether it had to be repaired from text."""
    if isinstance(v, float):
        return v, False
    s = re.sub(r"[^0-9.]", "", str(v))
    s = re.sub(r"\.+", ".", s)
    if not s or s == ".":
        return None, False
    return float(s), True


def read_daily(xls: Path) -> pd.DataFrame:
    """Long table plant, date, mgd, repaired (text fixed or decimal slip)."""
    import xlrd

    book = xlrd.open_workbook(str(xls))
    rows = []
    for sh in book.sheets():
        year = int(sh.name)
        for plant, top in BLOCKS.items():
            assert plant in sh.cell_value(top, 1).lower(), (year, plant)
            assert int(sh.cell_value(top + 1, 1)) == year, (year, plant)
            assert sh.cell_value(top + 4, 2) == "MGD", (year, plant)
            for month in range(1, 13):
                for day in range(1, 32):
                    r = top + 4 + day
                    assert int(sh.cell_value(r, 1)) == day, (year, plant, r)
                    try:
                        date = dt.date(year, month, day)
                    except ValueError:
                        continue
                    v, fixed = _number(sh.cell_value(r, month + 1))
                    if v is None:
                        continue
                    if v > DECIMAL_SLIP_MGD:
                        v, fixed = v / 10, True
                    rows.append((plant, pd.Timestamp(date), v, fixed))
    return pd.DataFrame(rows, columns=["plant", "date", "mgd", "repaired"])


def annual(daily: pd.DataFrame, min_days: int = 330) -> pd.DataFrame:
    """Acre feet per model year (November to October) for each plant and both.

    A model year counts only if each plant reports at least min_days days.
    """
    d = daily.assign(model_year=daily.date.dt.year + (daily.date.dt.month >= 11).astype(int))
    g = d.groupby(["model_year", "plant"]).mgd.agg(["sum", "count"]).unstack("plant")
    g = g.reindex(columns=pd.MultiIndex.from_product([["sum", "count"], list(BLOCKS)]))
    ok = (g["count"].fillna(0) >= min_days).all(axis=1)
    out = (g["sum"] * MGD_DAY_AF)[ok]
    out.columns.name = None
    out["plants"] = out.sum(axis=1)
    return out
