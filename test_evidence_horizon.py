"""Evidence horizon tests — PHASE4.md ticket 16.

Verifies that uncertainty bands widen past each output's evidence horizon,
and that the ``beyond_evidence`` flag flips at 3× the horizon.

    pytest test_evidence_horizon.py -v
"""

from __future__ import annotations

import pytest

from engine.contract import (
    BAND_WIDENING_RATE,
    BEYOND_EVIDENCE_MULTIPLIER,
    OUTPUT_META,
    output_record,
)
from engine.models import MODEL_IDS
from engine.stock_flow import StockFlowEngine


@pytest.fixture(scope="module")
def engine():
    return StockFlowEngine(tier="local")


class TestEvidenceHorizon:

    def test_band_widens_past_horizon(self):
        """At 2× the evidence horizon, bands must be wider than at 1×."""
        for name in MODEL_IDS:
            horizon = OUTPUT_META[name]["evidence_horizon_years"]
            rec_at_1x = output_record(
                name, 0.0, display_min=-1.0, display_max=1.0,
                years_elapsed=horizon,
            )
            rec_at_2x = output_record(
                name, 0.0, display_min=-1.0, display_max=1.0,
                years_elapsed=2 * horizon,
            )
            width_1x = rec_at_1x["band_high"] - rec_at_1x["band_low"]
            width_2x = rec_at_2x["band_high"] - rec_at_2x["band_low"]
            assert width_2x > width_1x, (
                f"{name}: band at 2× horizon ({width_2x:.4f}) should be wider "
                f"than at 1× ({width_1x:.4f})"
            )

    def test_no_widening_before_horizon(self):
        """Before the evidence horizon, bands should not widen."""
        for name in MODEL_IDS:
            horizon = OUTPUT_META[name]["evidence_horizon_years"]
            if horizon < 2:
                continue
            rec = output_record(
                name, 0.0, display_min=-1.0, display_max=1.0,
                years_elapsed=horizon - 1,
            )
            assert rec["band_low"] == rec["band_high"] == 0.0, (
                f"{name}: bands should be zero-width before evidence horizon"
            )

    def test_beyond_evidence_flag_at_3x(self):
        """The beyond_evidence flag must be False at 3× and True past 3×."""
        for name in MODEL_IDS:
            horizon = OUTPUT_META[name]["evidence_horizon_years"]
            threshold = int(horizon * BEYOND_EVIDENCE_MULTIPLIER)

            rec_at = output_record(
                name, 0.0, display_min=-1.0, display_max=1.0,
                years_elapsed=threshold,
            )
            rec_past = output_record(
                name, 0.0, display_min=-1.0, display_max=1.0,
                years_elapsed=threshold + 1,
            )
            assert not rec_at["beyond_evidence"], (
                f"{name}: beyond_evidence should be False at exactly 3× horizon"
            )
            assert rec_past["beyond_evidence"], (
                f"{name}: beyond_evidence should be True past 3× horizon"
            )

    def test_evidence_horizon_declared(self):
        """Every output must declare an evidence_horizon_years."""
        for name in MODEL_IDS:
            assert "evidence_horizon_years" in OUTPUT_META[name]
            assert OUTPUT_META[name]["evidence_horizon_years"] > 0

    def test_output_record_carries_horizon(self):
        """The §8 output record must include evidence_horizon_years."""
        for name in MODEL_IDS:
            rec = output_record(
                name, 0.0, display_min=-1.0, display_max=1.0,
                years_elapsed=10,
            )
            assert "evidence_horizon_years" in rec
            assert rec["evidence_horizon_years"] == OUTPUT_META[name]["evidence_horizon_years"]


class TestEvidenceHorizonIntegration:
    """Verify bands widen in actual engine trajectories."""

    def test_stock_flow_bands_widen(self, engine):
        traj = engine.simulate(controls={}, horizon_years=200)

        for name in MODEL_IDS:
            horizon = OUTPUT_META[name]["evidence_horizon_years"]
            if horizon >= 200:
                continue

            at_horizon = traj[horizon - 1][name]
            at_2x = traj[min(2 * horizon - 1, 199)][name]
            width_h = at_horizon["band_high"] - at_horizon["band_low"]
            width_2x = at_2x["band_high"] - at_2x["band_low"]
            assert width_2x > width_h, (
                f"{name}: engine bands at 2× ({width_2x:.4f}) should exceed "
                f"bands at 1× ({width_h:.4f})"
            )

    def test_beyond_evidence_in_trajectory(self, engine):
        """In a long trajectory, beyond_evidence eventually flips for short-horizon outputs."""
        traj = engine.simulate(controls={}, horizon_years=200)
        ndvi_last = traj[-1]["ndvi"]
        assert ndvi_last["beyond_evidence"], (
            "NDVI (24yr horizon) should be beyond_evidence at year 225"
        )
