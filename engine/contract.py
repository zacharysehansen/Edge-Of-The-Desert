"""The output record every output carries at every year, and the v5 output list.

``provenance`` is mandatory. ``evidence_horizon_years`` is how many years of
record the output was fitted or checked on; past it the display band widens.
It is None until that output's data pull and validation are done, and an
output with no horizon gets no widening.
"""

from __future__ import annotations

from typing import Literal

Provenance = Literal["measured", "modelled", "declared", "extrapolated"]

# The eight v5 outputs (README, "Outputs"). Order is the display order.
OUTPUT_META: dict[str, dict] = {
    "urban_groundwater": {
        "label": "Water table under the city",
        "unit": "ft below land surface",
        "better": "lower",
        "provenance": "modelled",
        "evidence_horizon_years": None,
    },
    "recharge_groundwater": {
        "label": "Water table in the recharge zone",
        "unit": "ft below land surface",
        "better": "lower",
        "provenance": "modelled",
        "evidence_horizon_years": None,
    },
    "river": {
        "label": "Flowing river",
        "unit": "acre feet a year",
        "better": "higher",
        "provenance": "modelled",
        "evidence_horizon_years": None,
    },
    "greenness": {
        "label": "Urban greenness",
        "unit": "index (today = 100)",
        "better": "higher",
        "provenance": "modelled",
        "evidence_horizon_years": None,
    },
    "wildfire": {
        "label": "Wildfire risk",
        "unit": "class (1 low, 2 medium, 3 high)",
        "better": "lower",
        "provenance": "modelled",
        "evidence_horizon_years": None,
    },
    "birds": {
        "label": "Birds",
        "unit": "index (today = 100)",
        "better": "higher",
        "provenance": "modelled",
        "evidence_horizon_years": None,
    },
    "fish": {
        "label": "Native fish habitat",
        "unit": "miles flowing all year",
        "better": "higher",
        "provenance": "modelled",
        "evidence_horizon_years": None,
    },
    "mammals": {
        "label": "Desert mammals",
        "unit": "index (today = 100)",
        "better": "higher",
        "provenance": "declared",
        "evidence_horizon_years": None,
    },
}
OUTPUT_IDS = tuple(OUTPUT_META)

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
    if horizon is None:
        return (value, value, False)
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
