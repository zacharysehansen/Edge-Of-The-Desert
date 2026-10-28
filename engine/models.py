"""ONNX model loading and Layer 1 inference.

Extracted from slider_sensitivity.py's Runner class.  Layer 1 is a climate
model (PHASE3_PLAN.md §4): human deltas are held at zero and Layer 2 supplies
the entire human response.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
STATS_PATH = ROOT / "frontend" / "computed_stats.json"

MODEL_IDS = {
    "grace": "grace",
    "ndvi": "ndvi",
    "groundwater": "groundwater",
    "surface_water": "surface_water",
    "wildfire": "wildfire_monthly",
    "wildlife": "wildlife",
}

RESIDUAL_TARGETS = {
    "grace": "grace_groundwater_anomaly",
    "ndvi": "ndvi",
    "groundwater": "depth_to_water_anomaly_ft",
    "surface_water": "discharge_log_anomaly",
}

HUMAN_SLIDERS = [
    "population",
    "irrigation_total_withdrawal_mgd",
    "public_supply_groundwater_mgd",
    "impervious_pct",
    "mead_pool_elevation",
]

CLIMATE_SLIDERS = ["precipitation_mm_day", "temperature_2m_c", "nclimdiv_pdsi"]

DRIVER_SOURCE = {
    "population": "population",
    "irrigation_total_withdrawal_mgd": "irrigation_total_withdrawal_mgd",
    "public_supply_groundwater_mgd": "public_supply_groundwater_mgd",
    "impervious_pct": "impervious_pct",
    "mead_pool_elevation": "mead_pool_elevation",
    "precipitation_mm_day": "precipitation_mm_day",
    "temperature_2m_c": "temperature_2m_c",
    "nclimdiv_pdsi": "nclimdiv_pdsi",
    "nclimdiv_temperature_c": "temperature_2m_c",
    "nclimdiv_precipitation_mm_day": "precipitation_mm_day",
}

TEMPORAL_DRIVERS = [*DRIVER_SOURCE, "usdm_dsci", "mead_total_release"]
ANOMALY_DRIVERS = [
    "temperature_2m_c",
    "precipitation_mm_day",
    "nclimdiv_temperature_c",
    "nclimdiv_precipitation_mm_day",
]

MEAD_TOTAL_RELEASE = 12657.0


def load_stats() -> tuple[dict, dict]:
    stats = json.loads(STATS_PATH.read_text())
    return stats["SLIDER_STATS"], stats["OUTPUT_STATS"]


def load_derived() -> dict:
    return json.loads(STATS_PATH.read_text()).get("DERIVED", {})


class ModelSet:
    """Loads all six ONNX models and provides raw inference."""

    def __init__(self):
        self.sessions: dict[str, ort.InferenceSession] = {}
        self.feature_names: dict[str, list[str]] = {}
        for key, stem in MODEL_IDS.items():
            self.sessions[key] = ort.InferenceSession(
                str(MODEL_DIR / f"{stem}.onnx")
            )
            self.feature_names[key] = json.loads(
                (MODEL_DIR / f"{stem}_feature_names.json").read_text()
            )

    def predict(self, key: str, catalog: dict) -> float:
        names = self.feature_names[key]
        vec = np.array(
            [[float(catalog.get(n, 0.0)) for n in names]], dtype=np.float32
        )
        sess = self.sessions[key]
        return float(
            sess.run(None, {sess.get_inputs()[0].name: vec})[0].ravel()[0]
        )


def dsci_from_pdsi(pdsi: float) -> float:
    return max(0.0, min(500.0, 114.109 - 37.231 * pdsi))


def wrap_month(month: int) -> int:
    return (int(round(month)) - 1) % 12 + 1


class Catalog:
    """Builds the feature catalog for inference, mirroring frontend/catalog.js."""

    def __init__(self, slider_stats: dict):
        self.policy = {
            k: v["policy"] for k, v in slider_stats.items() if "policy" in v
        }
        self.zero = {k: 0.0 for k in self.policy}
        self.derived = load_derived()

    def slider_raw(self, key: str, delta: float, month: int) -> float:
        p = self.policy[key]
        seasonal = p["seasonal"][wrap_month(month) - 1]
        if p["mode"] == "scale":
            return p["baseline"] * (1 + delta / 100.0) * seasonal
        return p["baseline"] + delta + seasonal

    def driver_at(self, name: str, deltas: dict, month: int) -> float:
        if name == "mead_total_release":
            return MEAD_TOTAL_RELEASE
        if name == "usdm_dsci":
            return dsci_from_pdsi(
                self.slider_raw(
                    "nclimdiv_pdsi", deltas.get("nclimdiv_pdsi", 0.0), month
                )
            )
        source = DRIVER_SOURCE[name]
        return self.slider_raw(source, deltas.get(source, 0.0), month)

    def _series(self, name: str, deltas: dict, month: int, elapsed: int):
        def at(offset: int) -> float:
            applied = deltas if offset < elapsed else self.zero
            return self.driver_at(name, applied, month - offset)
        return at

    @staticmethod
    def _mean(at, first: int, count: int) -> float:
        return sum(at(j) for j in range(first, first + count)) / count

    def build(self, sv: dict, month: int, elapsed: int) -> dict:
        angle = 2 * math.pi * (month - 1) / 12
        cat: dict = {
            "month_sin": math.sin(angle),
            "month_cos": math.cos(angle),
            "grace_available": 1.0,
            "year_linear": 19.0,
        }

        series = {n: self._series(n, sv, month, elapsed) for n in TEMPORAL_DRIVERS}
        for name, at in series.items():
            cat[name] = at(0)
            cat[f"{name}_lag1"] = at(1)
            cat[f"{name}_lag3"] = at(3)
            cat[f"{name}_lag6"] = at(6)
            cat[f"{name}_roll3"] = self._mean(at, 1, 3)
            cat[f"{name}_roll6"] = self._mean(at, 1, 6)
            cat[f"{name}_roll12"] = self._mean(at, 1, 12)

        for name in ANOMALY_DRIVERS:
            at = series[name]
            anom = lambda j, at=at: at(j) - self._mean(at, j + 1, 12)  # noqa: E731
            cat[f"{name}_anomaly"] = anom(0)
            cat[f"{name}_anomaly_lag1"] = anom(1)
            cat[f"{name}_anomaly_roll3"] = (anom(1) + anom(2) + anom(3)) / 3

        cat["precip_x_impervious"] = cat["precipitation_mm_day"] * cat["impervious_pct"]
        cat["precip_x_temperature"] = (
            cat["precipitation_mm_day"] * cat["temperature_2m_c"]
        )
        cat["nclimdiv_precip_x_temperature"] = (
            cat["nclimdiv_precipitation_mm_day"] * cat["nclimdiv_temperature_c"]
        )

        g = self.derived.get("gldas_tws_proxy_delta")
        if g:
            c = g["coefficients"]
            cat["gldas_tws_proxy_delta"] = (
                g["intercept"]
                + c["precipitation_mm_day"] * cat["precipitation_mm_day"]
                + c["precipitation_mm_day_lag1"] * cat["precipitation_mm_day_lag1"]
                + c["temperature_2m_c"] * cat["temperature_2m_c"]
                + c["month_sin"] * cat["month_sin"]
                + c["month_cos"] * cat["month_cos"]
            )

        def jja(at) -> float:
            vals = [at(j) for j in range(12) if 6 <= wrap_month(month - j) <= 8]
            return sum(vals) / len(vals)

        pdsi, temp = series["nclimdiv_pdsi"], series["nclimdiv_temperature_c"]
        precip = series["nclimdiv_precipitation_mm_day"]
        precip_annual = self._mean(precip, 0, 12) * 12
        cat["nclimdiv_pdsi_annual_mean"] = self._mean(pdsi, 0, 12)
        cat["nclimdiv_pdsi_annual_mean_lag1"] = self._mean(pdsi, 12, 12)
        cat["nclimdiv_pdsi_jja_mean"] = jja(pdsi)
        cat["nclimdiv_temperature_c_annual_mean"] = self._mean(temp, 0, 12)
        cat["nclimdiv_temperature_c_jja_mean"] = jja(temp)
        cat["nclimdiv_precipitation_mm_day_annual_sum"] = precip_annual
        cat["nclimdiv_precipitation_mm_day_annual_sum_lag1"] = (
            self._mean(precip, 12, 12) * 12
        )
        cat["nclimdiv_log_precip_annual"] = math.log1p(max(0.0, precip_annual))
        return cat


def fill_response_features(cat: dict, history: dict[str, list[float]]) -> dict:
    for key, base in RESIDUAL_TARGETS.items():
        h = history[key]
        cat[base] = h[-1]
        cat[f"{base}_lag1"] = h[-1]
        cat[f"{base}_lag3"] = h[-3]
        cat[f"{base}_roll3"] = float(np.mean(h[-3:]))
        cat[f"{base}_roll6"] = float(np.mean(h[-6:]))
    cat["grace_groundwater_anomaly_annual_mean"] = float(
        np.mean(history["grace"][-12:])
    )
    cat["ndvi_annual_mean"] = float(np.mean(history["ndvi"][-12:]))
    cat["ndvi_jja_mean"] = cat["ndvi_annual_mean"]
    cat["ndvi_annual_mean_lag1"] = float(np.mean(history["ndvi"][-24:-12]))
    return cat
