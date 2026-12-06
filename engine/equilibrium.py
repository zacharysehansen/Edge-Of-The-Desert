"""Equilibrium-response emulator — PHASE4.md §4.2 Course C.

Sweeps the six shipped ONNX models over a grid of climate states, fits a
smooth polynomial surface per model, and provides ``equilibrium(climate)``
as the engine's answer to "what does a year of this climate look like?"

The stock-and-flow engine relaxes toward this equilibrium at the measured
``reversion_per_month`` rate, replacing month-to-month residual iteration
which diverges (PHASE4.md §4.1).
"""

from __future__ import annotations

import json
import math
from itertools import product
from pathlib import Path

import numpy as np

from engine.models import (
    CLIMATE_SLIDERS,
    MODEL_IDS,
    Catalog,
    ModelSet,
    fill_response_features,
    load_stats,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "model" / "equilibrium_surfaces.json"

# Grid per climate dimension, in slider units (deg C offset, % of normal
# precipitation, PDSI offset).  Rebuilt 2026-11-24 to span what the climate
# futures actually generate over 100 years (engine/climate.py, 200 seeds,
# every mode: temperature -1.3..+4.0, precipitation -100..+130 %, PDSI
# -7.5..+8.2).  The old grid stopped at the sliders' historical p5/p95, so
# most simulated years were extrapolated by a fitted polynomial.  Outside
# this grid the emulator clamps to the nearest edge; it never extrapolates.
TEMP_GRID = np.arange(-1.5, 4.51, 0.5)
PRECIP_GRID = np.arange(-100.0, 140.1, 10.0)
PDSI_GRID = np.arange(-8.0, 8.51, 0.5)


def _sweep_grid(
    model_set: ModelSet,
    catalog: Catalog,
    month: int = 7,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate all models over a climate grid.

    Returns (features_matrix, {model_key: predictions}).
    """
    points = list(product(TEMP_GRID, PRECIP_GRID, PDSI_GRID))
    features = np.zeros((len(points), 3))
    predictions: dict[str, list[float]] = {k: [] for k in MODEL_IDS}

    _, output_stats = load_stats()
    seed = {k: output_stats[k]["baseline"] for k in output_stats}

    zero = {k: 0.0 for k in catalog.policy}
    history = {
        k: [seed.get(k, 0.0)] * 24
        for k in ("grace", "ndvi", "groundwater", "surface_water")
    }

    for i, (temp, precip, pdsi) in enumerate(points):
        features[i] = [temp, precip, pdsi]
        sv = dict(zero)
        sv["temperature_2m_c"] = temp
        sv["precipitation_mm_day"] = precip
        sv["nclimdiv_pdsi"] = pdsi

        cat = fill_response_features(
            catalog.build(sv, month, 12), history
        )

        for key in MODEL_IDS:
            pred = model_set.predict(key, cat)
            predictions[key].append(pred)

    pred_arrays = {k: np.array(v) for k, v in predictions.items()}
    return features, pred_arrays


def _fit_polynomial(
    features: np.ndarray,
    targets: np.ndarray,
    degree: int = 2,
) -> tuple[np.ndarray, float]:
    """Fit a polynomial surface and return (coefficients, R²).

    Features are [temp, precip, pdsi].  Polynomial terms up to the
    given degree are generated.
    """
    design = _poly_features(features, degree)
    coeffs, residuals, _, _ = np.linalg.lstsq(design, targets, rcond=None)
    pred = design @ coeffs
    ss_res = np.sum((targets - pred) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return coeffs, r2


def _poly_features(X: np.ndarray, degree: int) -> np.ndarray:
    """Generate polynomial features up to given degree.

    For 3 inputs and degree 2, produces: [1, t, p, d, t², tp, td, p², pd, d²]
    """
    n = X.shape[0]
    terms = [np.ones(n)]
    if degree >= 1:
        for j in range(3):
            terms.append(X[:, j])
    if degree >= 2:
        for j in range(3):
            for k in range(j, 3):
                terms.append(X[:, j] * X[:, k])
    if degree >= 3:
        for j in range(3):
            for k in range(j, 3):
                for m in range(k, 3):
                    terms.append(X[:, j] * X[:, k] * X[:, m])
    return np.column_stack(terms)


def build_table(month: int = 7) -> dict:
    """Sweep the six ONNX models over the grid and keep every answer.

    The emulator interpolates this table linearly (and clamps at its edges),
    so at every grid point it returns exactly what the trained models said.
    """
    slider_stats, _ = load_stats()
    model_set = ModelSet()
    catalog = Catalog(slider_stats)
    _, predictions = _sweep_grid(model_set, catalog, month)
    shape = (len(TEMP_GRID), len(PRECIP_GRID), len(PDSI_GRID))
    return {
        "method": "grid",
        "month": month,
        "grid": {
            "temperature_2m_c": TEMP_GRID.tolist(),
            "precipitation_mm_day": PRECIP_GRID.tolist(),
            "nclimdiv_pdsi": PDSI_GRID.tolist(),
        },
        "table": {
            key: np.round(predictions[key].reshape(shape), 7).tolist()
            for key in MODEL_IDS
        },
    }


def build_surfaces(
    month: int = 7,
    degree: int = 2,
) -> dict:
    """Sweep the ONNX grid and fit polynomial surfaces (the pre-2026-11-24
    method, kept for comparison; the engine now uses :func:`build_table`).

    Returns a dict with per-model coefficients and R² values.
    """
    slider_stats, output_stats = load_stats()
    model_set = ModelSet()
    catalog = Catalog(slider_stats)

    features, predictions = _sweep_grid(model_set, catalog, month)

    surfaces = {}
    for key in MODEL_IDS:
        coeffs, r2 = _fit_polynomial(features, predictions[key], degree)
        surfaces[key] = {
            "coefficients": coeffs.tolist(),
            "r_squared": r2,
            "degree": degree,
            "n_points": len(features),
        }

    return {
        "month": month,
        "degree": degree,
        "grid": {
            "temperature_2m_c": TEMP_GRID.tolist(),
            "precipitation_mm_day": PRECIP_GRID.tolist(),
            "nclimdiv_pdsi": PDSI_GRID.tolist(),
        },
        "surfaces": surfaces,
    }


class EquilibriumEmulator:
    """Fast polynomial emulator for climate equilibrium responses.

    Loaded from saved surfaces or built on demand.
    """

    def __init__(self, surfaces: dict | None = None):
        if surfaces is None:
            surfaces = self._load_or_build()
        self.method = surfaces.get("method", "polynomial")
        if self.method == "grid":
            from scipy.interpolate import RegularGridInterpolator

            g = surfaces["grid"]
            self._axes = [
                np.array(g["temperature_2m_c"]),
                np.array(g["precipitation_mm_day"]),
                np.array(g["nclimdiv_pdsi"]),
            ]
            self._interp = {
                key: RegularGridInterpolator(self._axes, np.array(values))
                for key, values in surfaces["table"].items()
            }
            # Exact at every grid point by construction.
            self.r_squared = {key: 1.0 for key in self._interp}
            return
        self.degree = surfaces["degree"]
        self.coefficients: dict[str, np.ndarray] = {
            k: np.array(v["coefficients"])
            for k, v in surfaces["surfaces"].items()
        }
        self.r_squared: dict[str, float] = {
            k: v["r_squared"] for k, v in surfaces["surfaces"].items()
        }

    @staticmethod
    def _load_or_build() -> dict:
        if CACHE_PATH.exists():
            return json.loads(CACHE_PATH.read_text())
        surfaces = build_table()
        CACHE_PATH.write_text(json.dumps(surfaces))
        return surfaces

    def predict(
        self,
        temperature_delta: float = 0.0,
        precipitation_delta: float = 0.0,
        pdsi_delta: float = 0.0,
    ) -> dict[str, float]:
        """Predict equilibrium response for a climate state.

        Parameters are slider deltas (same units as the user interface).
        """
        if self.method == "grid":
            point = [
                float(np.clip(v, axis[0], axis[-1]))
                for v, axis in zip(
                    (temperature_delta, precipitation_delta, pdsi_delta), self._axes
                )
            ]
            return {key: float(f([point])[0]) for key, f in self._interp.items()}
        x = np.array([[temperature_delta, precipitation_delta, pdsi_delta]])
        design = _poly_features(x, self.degree)
        return {
            key: float((design @ coeffs)[0])
            for key, coeffs in self.coefficients.items()
        }

    def summary(self) -> str:
        lines = ["Equilibrium emulator:"]
        for key in MODEL_IDS:
            r2 = self.r_squared.get(key, 0.0)
            lines.append(f"  {key:16s}  R² = {r2:.4f}")
        return "\n".join(lines)


if __name__ == "__main__":
    print("Sweeping the six models over the climate grid...")
    surfaces = build_table()
    CACHE_PATH.write_text(json.dumps(surfaces))
    print(f"Saved to {CACHE_PATH}")

    emulator = EquilibriumEmulator(surfaces)
    print(emulator.summary())

    print("\nSpot checks:")
    for label, t, p, d in [
        ("baseline", 0, 0, 0),
        ("hot-dry", 0.5, -20, -1),
        ("wet-cool", -0.5, 30, 1.5),
    ]:
        result = emulator.predict(t, p, d)
        vals = "  ".join(f"{k}: {v:+.4f}" for k, v in result.items())
        print(f"  {label:12s}  {vals}")
