"""Stateless simulation core.

``simulate(deltas, month, duration_months)`` runs the full three-layer stack
— Layer 1 (learned climate), Layer 2 (structural human response), Layer 3
(mean-reversion integration) — and returns one output record per model,
each matching the §8 output contract.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

from engine.contract import output_record  # noqa: E402
from engine.models import (  # noqa: E402
    HUMAN_SLIDERS,
    MODEL_IDS,
    RESIDUAL_TARGETS,
    Catalog,
    ModelSet,
    fill_response_features,
    load_stats,
)

STATS_PATH = ROOT / "frontend" / "computed_stats.json"

from structural import Structural  # noqa: E402


def _load_output_stats() -> dict:
    return json.loads(STATS_PATH.read_text())["OUTPUT_STATS"]


class Engine:
    """Wraps the three-layer inference stack.

    Instantiate once; call :meth:`simulate` per scenario.
    """

    def __init__(self, *, tier: str = "regional"):
        self.tier = tier
        self.slider_stats, self.output_stats = load_stats()
        self.model_set = ModelSet()
        self.catalog = Catalog(self.slider_stats)
        self.seed = {
            k: self.output_stats[k]["baseline"] for k in self.output_stats
        }
        self.zero = dict(self.catalog.zero)

        if tier == "local":
            from structural import build_local_params  # noqa: E402

            self.structural = Structural(params=build_local_params())
        else:
            self.structural = Structural()

        self._default_residuals: dict[str, float] | None = None

    def climate_only(self, sv: dict) -> dict:
        return {
            k: (0.0 if k in HUMAN_SLIDERS else v) for k, v in sv.items()
        }

    def _raw_residuals(self, sv: dict, month: int, elapsed: int) -> dict:
        history = {k: [self.seed[k]] * 24 for k in RESIDUAL_TARGETS}
        cat = fill_response_features(
            self.catalog.build(self.climate_only(sv), month, elapsed), history
        )
        return {
            key: self.model_set.predict(key, cat) for key in MODEL_IDS
        }

    def default_residuals(self, month: int, elapsed: int) -> dict:
        if self._default_residuals is None:
            self._default_residuals = self._raw_residuals(self.zero, month, elapsed)
        return self._default_residuals

    def _one_step(self, sv: dict, month: int, elapsed: int) -> dict:
        """Full shipped stack: Layer 1 + Layer 3 + Layer 2."""
        bias = self.default_residuals(month, elapsed)
        outputs = self._raw_residuals(sv, month, elapsed)
        structural = self.structural.response(sv, month, elapsed)

        out = {}
        for key, model_output in outputs.items():
            value = model_output
            if key in RESIDUAL_TARGETS:
                forcing = model_output - bias[key]
                value = (
                    self.seed[key]
                    + bias[key]
                    + self.structural.integrate_learned_residual(
                        key, forcing, elapsed
                    )
                )
            out[key] = value + structural.get(key, {}).get("total", 0.0)
        return out

    def _to_stock(self, key: str, anomaly_value: float) -> float:
        """Convert anomaly-space value to stock units."""
        stock = self.output_stats[key].get("stock", {})
        ref = stock.get("stock_reference", 0.0)
        scale = stock.get("stock_scale", 1.0)
        if scale == "exponential":
            log_baseline = stock.get("stock_log_baseline", 0.0)
            return ref * math.exp(anomaly_value - (-self.seed.get(key, 0.0)))
        return ref + anomaly_value * scale

    def simulate(
        self,
        deltas: dict | None = None,
        month: int = 7,
        duration_months: int = 12,
        tier: str | None = None,
    ) -> dict[str, dict]:
        """Run the full stack and return the §8 output contract per model.

        Parameters
        ----------
        deltas : dict
            Slider policy deltas (keys from SLIDER_STATS).
        month : int
            Target month of year (1–12).
        duration_months : int
            How long the scenario has been held.
        tier : str, optional
            Override the engine's default tier for this call.

        Returns
        -------
        dict[str, dict]
            One output record per model, matching the PHASE4.md §8 contract.
        """
        sv = dict(self.zero)
        if deltas:
            sv.update(deltas)

        raw = self._one_step(sv, month, duration_months)
        structural = self.structural.response(sv, month, duration_months)
        band = self.structural.response_band(sv, month, duration_months)

        result = {}
        for key in MODEL_IDS:
            ostats = self.output_stats[key]
            stock = ostats.get("stock", {})

            value = raw[key]
            stock_value = self._to_stock(key, value)

            display_min = stock.get("stock_display_min", ostats["min"])
            display_max = stock.get("stock_display_max", ostats["max"])

            band_data = band["outputs"].get(key, {})
            band_total = band_data.get("total", [0, 0])

            if stock.get("stock_scale") == "exponential":
                band_low = stock_value
                band_high = stock_value
            else:
                ref = stock.get("stock_reference", 0.0)
                sc = stock.get("stock_scale", 1.0) if stock.get("stock_scale") != "exponential" else 1.0
                base_anom = value - structural.get(key, {}).get("total", 0.0)
                band_low = ref + (base_anom + band_total[0]) * sc
                band_high = ref + (base_anom + band_total[1]) * sc

            result[key] = output_record(
                key,
                stock_value,
                display_min=display_min,
                display_max=display_max,
                band_low=band_low,
                band_high=band_high,
                beyond_evidence=False,
            )
            result[key]["anomaly"] = value
            result[key]["structural_total"] = structural.get(key, {}).get(
                "total", 0.0
            )

        return result


_engine: Engine | None = None


def _get_engine(tier: str = "regional") -> Engine:
    global _engine
    if _engine is None or _engine.tier != tier:
        _engine = Engine(tier=tier)
    return _engine


def simulate(
    deltas: dict | None = None,
    month: int = 7,
    duration_months: int = 12,
    tier: str = "regional",
) -> dict[str, dict]:
    """Run a single scenario and return the §8 output contract.

    This is the public API.  The engine is created on first call and cached.
    """
    return _get_engine(tier).simulate(
        deltas=deltas,
        month=month,
        duration_months=duration_months,
    )
