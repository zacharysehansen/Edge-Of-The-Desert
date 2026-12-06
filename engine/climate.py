"""Climate futures — PHASE4.md §11.

Three modes for the stock-flow engine's climate forcing:

- ``hold``: current climate mean with natural year-to-year variability.
- ``observed_trend``: temperature follows the nClimDiv 1895–2026 OLS trend
  (+0.0137 °C/yr); precipitation mean stays flat but variance widens.
- ``hot_dry``: 2× observed warming, declining precipitation and PDSI.

Variability is block-resampled from the detrended nClimDiv record (10-year
blocks, preserving decadal autocorrelation) with a fixed seed per session.

Also provides the CRSS-sourced BAU Mead trajectory: CAP depletion decline
mapped to a pool-elevation offset via the tier structure.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NCLIMDIV_PATH = ROOT / "data" / "Final" / "nclimdiv_monthly.csv"
CRSS_PATH = ROOT / "data" / "processed" / "projections" / "az_depletions_crss.csv"

TEMP_TREND_C_PER_YEAR = 0.0137
TEMP_INTERCEPT_C = -8.15

BLOCK_SIZE = 10
# Precipitation cannot fall below zero: -100 % of normal.
NO_RAIN_PCT = -100.0
START_YEAR = 2025


def _load_annual_residuals() -> dict[str, np.ndarray]:
    """Load nClimDiv, compute annual means, detrend temperature."""
    by_year: dict[int, dict[str, list[float]]] = {}
    with open(NCLIMDIV_PATH) as f:
        for row in csv.DictReader(f):
            yr = int(row["year_month"][:4])
            if yr not in by_year:
                by_year[yr] = {"temp": [], "precip": [], "pdsi": []}
            by_year[yr]["temp"].append(float(row["nclimdiv_temperature_c"]))
            by_year[yr]["precip"].append(float(row["nclimdiv_precipitation_mm_day"]))
            by_year[yr]["pdsi"].append(float(row["nclimdiv_pdsi"]))

    years, temps, precips, pdsis = [], [], [], []
    for yr in sorted(by_year):
        d = by_year[yr]
        if len(d["temp"]) < 12 and yr != max(by_year):
            continue
        years.append(yr)
        temps.append(float(np.mean(d["temp"])))
        precips.append(float(np.mean(d["precip"])))
        pdsis.append(float(np.mean(d["pdsi"])))

    years_arr = np.array(years)
    temp_trend = TEMP_TREND_C_PER_YEAR * years_arr + TEMP_INTERCEPT_C

    # Precipitation leaves here as percent of normal, the unit the precipitation
    # slider and the equilibrium emulator use ("scale" mode, % of normal).  It
    # used to leave in mm/day and was read as percent, which made every year's
    # rain anomaly about 100x too small (fixed 2026-11-24).
    precips_arr = np.array(precips)
    normal = float(np.mean(precips_arr))
    return {
        "temp": np.array(temps) - temp_trend,
        "precip": (precips_arr - normal) / normal * 100.0,
        "pdsi": np.array(pdsis) - np.mean(pdsis),
        "precip_normal_mm_day": normal,
    }


def _load_mead_bau() -> dict[int, float]:
    """Derive Mead pool elevation BAU offsets from CRSS CAP depletion.

    Inverts the Mead tier structure: 15 ft of pool decline per 192 KAF
    of AZ combined shortage (the 1090→1075 tier step).
    """
    if not CRSS_PATH.exists():
        return {}
    cap: dict[int, float] = {}
    with open(CRSS_PATH) as f:
        for row in csv.DictReader(f):
            if "CAP" in row["water_user"]:
                cap[int(row["year"])] = float(row["depletion_af"])
    if not cap:
        return {}

    years_sorted = sorted(cap)
    cap_base = cap[years_sorted[0]]
    ft_per_af_cut = 15.0 / 192_000

    bau: dict[int, float] = {}
    for yr in range(START_YEAR, START_YEAR + 300):
        if yr < years_sorted[0]:
            bau[yr] = 0.0
        elif yr in cap:
            bau[yr] = -(cap_base - cap[yr]) * ft_per_af_cut
        else:
            bau[yr] = bau.get(years_sorted[-1], 0.0)
    return bau


_RESIDUALS_CACHE: dict[str, np.ndarray] | None = None
_MEAD_BAU_CACHE: dict[int, float] | None = None


def residuals() -> dict[str, np.ndarray]:
    global _RESIDUALS_CACHE
    if _RESIDUALS_CACHE is None:
        _RESIDUALS_CACHE = _load_annual_residuals()
    return _RESIDUALS_CACHE


def mead_bau() -> dict[int, float]:
    global _MEAD_BAU_CACHE
    if _MEAD_BAU_CACHE is None:
        _MEAD_BAU_CACHE = _load_mead_bau()
    return _MEAD_BAU_CACHE


class ClimateFuture:
    """Year-dependent climate forcing for the stock-flow engine.

    Each call to :meth:`forcing` returns slider-equivalent offsets
    ``(temperature_delta, precipitation_delta, pdsi_delta)`` for one
    simulation year.  The same seed always produces the same sequence.
    """

    MODES = ("hold", "observed_trend", "hot_dry")

    HOT_DRY_TEMP_RATE = 0.027
    # -0.003 mm/day per year, expressed as percent of normal per year (the
    # precipitation unit the emulator reads); about -0.36 %/yr against the
    # nClimDiv normal of 0.844 mm/day, so -18 % by 2075.
    HOT_DRY_PRECIP_RATE_MM_DAY = -0.003
    HOT_DRY_PDSI_RATE = -0.020

    VARIANCE_GROWTH_OBSERVED = 0.3
    VARIANCE_GROWTH_HOT_DRY = 0.5

    def __init__(self, mode: str = "hold", seed: int = 42):
        if mode not in self.MODES:
            raise ValueError(f"Unknown climate mode: {mode!r}")
        self.mode = mode
        self.seed = seed
        self._noise: dict[str, np.ndarray] | None = None
        self._noise_len = 0

    def _ensure_noise(self, n: int) -> None:
        if self._noise is not None and self._noise_len >= n:
            return
        res = residuals()
        n_obs = len(res["temp"])
        rng = np.random.default_rng(self.seed)
        n_blocks = math.ceil(n / BLOCK_SIZE) + 1
        max_start = max(1, n_obs - BLOCK_SIZE)
        starts = rng.integers(0, max_start, size=n_blocks)

        noise: dict[str, list[float]] = {"temp": [], "precip": [], "pdsi": []}
        for start in starts:
            for k in noise:
                block = res[k][start : start + BLOCK_SIZE]
                noise[k].extend(block.tolist())

        self._noise = {k: np.array(v[:n]) for k, v in noise.items()}
        self._noise_len = n

    def _noise_at(self, idx: int) -> tuple[float, float, float]:
        self._ensure_noise(idx + 1)
        return (
            float(self._noise["temp"][idx]),
            float(self._noise["precip"][idx]),
            float(self._noise["pdsi"][idx]),
        )

    def forcing(self, year: int) -> tuple[float, float, float]:
        """Climate forcing deltas for *year* (slider-equivalent offsets)."""
        dt = max(0, year - START_YEAR)
        t_noise, p_noise, d_noise = self._noise_at(dt)

        if self.mode == "hold":
            return (t_noise, max(p_noise, NO_RAIN_PCT), d_noise)

        if self.mode == "observed_trend":
            temp = TEMP_TREND_C_PER_YEAR * dt + t_noise
            vf = 1.0 + self.VARIANCE_GROWTH_OBSERVED * dt / 100
            return (temp, max(p_noise * vf, NO_RAIN_PCT), d_noise * vf)

        # hot_dry
        temp = self.HOT_DRY_TEMP_RATE * dt + t_noise
        vf = 1.0 + self.VARIANCE_GROWTH_HOT_DRY * dt / 100
        precip_rate = (
            self.HOT_DRY_PRECIP_RATE_MM_DAY / residuals()["precip_normal_mm_day"] * 100.0
        )
        precip = precip_rate * dt + p_noise * vf
        pdsi = self.HOT_DRY_PDSI_RATE * dt + d_noise * vf
        return (temp, max(precip, NO_RAIN_PCT), pdsi)
