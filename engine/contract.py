"""The §8 output contract (PHASE4.md).

Every output at every timestep carries this shape.  ``provenance`` is mandatory.
"""

from __future__ import annotations

from typing import Literal

Provenance = Literal["measured", "modelled", "declared", "extrapolated"]

OUTPUT_META: dict[str, dict] = {
    "groundwater": {
        "unit": "ft below land surface",
        "provenance": "modelled",
        "evidence_horizon_years": 200,
    },
    "grace": {
        "unit": "anomaly (cm-eq water thickness)",
        "provenance": "modelled",
        "evidence_horizon_years": 131,
    },
    "ndvi": {
        "unit": "NDVI index",
        "provenance": "modelled",
        "evidence_horizon_years": 24,
    },
    "surface_water": {
        "unit": "cfs",
        "provenance": "modelled",
        "evidence_horizon_years": 46,
    },
    "wildfire": {
        "unit": "risk index",
        "provenance": "modelled",
        "evidence_horizon_years": 40,
    },
    "wildlife": {
        "unit": "abundance anomaly (per-route)",
        "provenance": "modelled",
        "evidence_horizon_years": 46,
    },
}

BEYOND_EVIDENCE_MULTIPLIER = 3.0
BAND_WIDENING_RATE = 0.02


def _evidence_widening(
    name: str,
    value: float,
    display_min: float,
    display_max: float,
    years_elapsed: int,
) -> tuple[float, float, bool]:
    """Compute evidence-horizon band widening and beyond_evidence flag.

    Rule: past the evidence horizon, bands widen linearly at
    ``BAND_WIDENING_RATE × display_range`` per year beyond the horizon.
    Past ``BEYOND_EVIDENCE_MULTIPLIER × evidence_horizon``, the flag flips.

        widening = BAND_WIDENING_RATE × (display_max − display_min)
                   × max(0, years_elapsed − evidence_horizon)
    """
    meta = OUTPUT_META[name]
    horizon = meta["evidence_horizon_years"]
    overshoot = max(0, years_elapsed - horizon)
    span = abs(display_max - display_min) or 1.0
    w = BAND_WIDENING_RATE * span * overshoot
    beyond = years_elapsed > horizon * BEYOND_EVIDENCE_MULTIPLIER
    return (value - w, value + w, beyond)


def output_record(
    name: str,
    value: float,
    *,
    display_min: float,
    display_max: float,
    band_low: float | None = None,
    band_high: float | None = None,
    provenance: Provenance | None = None,
    beyond_evidence: bool = False,
    years_elapsed: int = 0,
) -> dict:
    """Build one output record matching the §8 contract."""
    meta = OUTPUT_META[name]
    ev_lo, ev_hi, ev_beyond = _evidence_widening(
        name, value, display_min, display_max, years_elapsed,
    )
    if band_low is None:
        band_low = ev_lo
    else:
        band_low = min(band_low, ev_lo)
    if band_high is None:
        band_high = ev_hi
    else:
        band_high = max(band_high, ev_hi)

    return {
        "value": value,
        "unit": meta["unit"],
        "display_min": display_min,
        "display_max": display_max,
        "band_low": band_low,
        "band_high": band_high,
        "provenance": provenance or meta["provenance"],
        "beyond_evidence": beyond_evidence or ev_beyond,
        "evidence_horizon_years": meta["evidence_horizon_years"],
    }
