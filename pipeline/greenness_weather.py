"""Greenness and weather: the straight line the engine uses (greenness revision of 2026-12-11).

NOT a test fixed in advance. On December 11, 2026 five forms were compared on
the six cities' yearly changes in mean summer NDVI (greenness_report.table),
each scored by leaving one city out, and the first, straight lines in summer
temperature, summer rain and winter rain, was chosen. This script reproduces
that comparison and refits the chosen form on all six cities, which gives the
coefficients in engine/growth_data.json.

Each form regresses the change in NDVI from one year to the next on the changes
in its inputs, with no constant. A city's prediction comes from the other five.
The score is the root mean square error against a forecast of no change, pooled
and city by city.

    python -I pipeline/greenness_weather.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import greenness_report as R  # noqa: E402

FORMS = {
    "linear": ["temp_f", "rain_summer_in", "rain_winter_in"],
    "log rain": ["temp_f", "ls", "lw"],
    "square root rain": ["temp_f", "ss", "sw"],
    "log rain only": ["ls", "lw"],
    "linear rain only": ["rain_summer_in", "rain_winter_in"],
}
CHOSEN = "linear"


def changes() -> pd.DataFrame:
    t, _ = R.table()
    t = t.dropna(subset=["temp_f", "rain_summer_in", "rain_winter_in"]).sort_values(["city", "year"]).reset_index(drop=True)
    t["ls"], t["lw"] = np.log(t.rain_summer_in + 0.5), np.log(t.rain_winter_in + 0.5)
    t["ss"], t["sw"] = np.sqrt(t.rain_summer_in), np.sqrt(t.rain_winter_in)
    for v in ["ndvi", "temp_f", "rain_summer_in", "rain_winter_in", "ls", "lw", "ss", "sw"]:
        t["d_" + v] = t.groupby("city")[v].diff()
    return t[t.groupby("city").year.diff() == 1].reset_index(drop=True)


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def score(t: pd.DataFrame, form: list[str]) -> dict:
    X, y = t[["d_" + k for k in form]].values, t.d_ndvi.values
    pred = np.zeros(len(t))
    for c in t.city.unique():
        m = (t.city == c).values
        pred[m] = X[m] @ np.linalg.lstsq(X[~m], y[~m], rcond=None)[0]
    cities = {c: (rms((y - pred)[(t.city == c).values]), rms(y[(t.city == c).values])) for c in sorted(t.city.unique())}
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    xtx = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(xtx @ (X.T * res ** 2) @ X @ xtx))
    return {"error": rms(y - pred), "error_none": rms(y), "wins": sum(a < n for a, n in cities.values()),
            "cities": cities, "coef": dict(zip(form, b)), "se": dict(zip(form, se)), "changes": len(t)}


def check() -> dict:
    t = changes()
    out = {name: score(t, f) for name, f in FORMS.items()}
    for name, r in out.items():
        print(f"{name:18} error {r['error']:.5f} vs no change {r['error_none']:.5f}, better in {r['wins']} of 6 cities")
    c = out[CHOSEN]
    print("chosen:", {k: f"{v:.5f} (se {c['se'][k]:.5f})" for k, v in c["coef"].items()})
    engine = json.loads((ROOT / "engine" / "growth_data.json").read_text())["weather"]
    for k, v in c["coef"].items():
        assert abs(engine[k] - v) < 1e-9, f"engine weather coefficient {k} differs: {engine[k]} vs {v}"
    print("matches engine/growth_data.json")
    return out


if __name__ == "__main__":
    check()
