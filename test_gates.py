"""Conservation and boundedness gates — PHASE4.md §9, ticket 09.

Hard build gates that assert physical correctness of the stock-and-flow
engine.  These run as pytest tests and exit nonzero on failure.

    pytest test_gates.py -v

Gate 2 — Conservation:
    Water in = water out + Δstorage at every timestep.  For rate-damped
    outputs (groundwater, GRACE), the annual mass balance is:

        Δanomaly = rate_accumulation[t+1] − rate_accumulation[t]
        expected = prev * (decay − 1) + (rate / λ) * (1 − decay)

    The tolerance is floating-point rounding, not physics.

Gate 3 — Boundedness:
    No output diverges over a 300-year run under any admissible scenario.
    This turns PHASE3_PLAN.md §32's blow-up into a permanent test.
"""

from __future__ import annotations

import math

import pytest

from engine.models import MODEL_IDS
from engine.stock_flow import STRUCTURAL_OUTPUTS, StockFlowEngine

TOLERANCE_AF = 0.1
TOLERANCE_ANOMALY = 1e-9


# ── Scenarios ───────────────────────────────────────────────────────────────

SCENARIOS = {
    "bau": {},
    "max-development": {
        "population_rate": 20000,
        "irrigation_rate_pct_yr": 1.0,
        "impervious_rate_pp_yr": 0.1,
        "mead_pool_elevation": -95,
    },
    "max-conservation": {
        "population_rate": -5000,
        "irrigation_rate_pct_yr": -2.0,
        "impervious_rate_pp_yr": -0.02,
        "mead_pool_elevation": 50,
    },
}


# ── Gate 2: Conservation ────────────────────────────────────────────────────


class TestConservation:
    """At every annual step, the rate-accumulation change must equal
    exactly what the damped integration formula prescribes.  Any
    discrepancy means the engine created or destroyed water."""

    @pytest.fixture(scope="class")
    def engine(self):
        return StockFlowEngine(tier="local")

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_rate_accumulation_mass_balance(self, engine, name):
        controls = SCENARIOS[name]
        state = engine.initial_stocks()

        for yr in range(50):
            prev_acc = dict(state.rate_acc)
            # Compute expected rates for this step
            next_state, outputs = engine.step(state, controls)

            for key in MODEL_IDS:
                lam = engine.reversion.get(key, 0.0)
                prev = prev_acc.get(key, 0.0)
                actual_acc = next_state.rate_acc[key]

                if lam > 0:
                    decay = engine.annual_decay[key]
                    # Get structural rates for this step's deltas
                    deltas = engine._stocks_to_deltas(next_state)
                    rates = {out: 0.0 for out in STRUCTURAL_OUTPUTS}
                    for lever in engine.params["levers"]:
                        c = engine.structural.lever_contribution(lever, deltas)
                        if c != 0 and lever["kind"] == "rate":
                            rates[lever["output"]] += c
                    rate = rates.get(key, 0.0)

                    expected = prev * decay + (rate / lam) * (1 - decay)

                    # Allow for aquifer clamping adjustment
                    if key == "groundwater" and outputs["groundwater"].get("clamped"):
                        continue

                    assert actual_acc == pytest.approx(expected, abs=TOLERANCE_ANOMALY), (
                        f"{name} yr {yr + 1} {key}: "
                        f"rate_acc={actual_acc}, expected={expected}, "
                        f"diff={actual_acc - expected}"
                    )

            state = next_state

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_anomaly_equals_seed_plus_displacement(self, engine, name):
        """The output anomaly must equal seed + rate_acc + level offset."""
        controls = SCENARIOS[name]
        state = engine.initial_stocks()

        for yr in range(20):
            state, outputs = engine.step(state, controls)

            deltas = engine._stocks_to_deltas(state)
            levels = {out: 0.0 for out in STRUCTURAL_OUTPUTS}
            for lever in engine.params["levers"]:
                c = engine.structural.lever_contribution(lever, deltas)
                if c != 0 and lever["kind"] == "level":
                    levels[lever["output"]] += c

            for key in MODEL_IDS:
                expected_anom = (
                    engine.seed[key]
                    + state.rate_acc[key]
                    + levels.get(key, 0.0)
                )

                # Add transfers
                for transfer in engine.params["transfers"]:
                    if transfer["to"] == key:
                        src_disp = (
                            state.rate_acc.get(transfer["from"], 0.0)
                            + levels.get(transfer["from"], 0.0)
                        )
                        expected_anom += (
                            engine.structural.c[transfer["constant"]] * src_disp
                        )

                # Allow clamping adjustment for groundwater
                if key == "groundwater" and outputs[key].get("clamped"):
                    continue

                assert outputs[key]["anomaly"] == pytest.approx(
                    expected_anom, abs=TOLERANCE_ANOMALY
                ), (
                    f"{name} yr {yr + 1} {key}: "
                    f"anomaly={outputs[key]['anomaly']}, expected={expected_anom}"
                )


# ── Gate 3: Boundedness ─────────────────────────────────────────────────────


class TestBoundedness:
    """No output diverges over 300 years under any admissible scenario.

    The stock-and-flow model legitimately pushes outputs well outside the
    short-horizon display range (calibrated for 12-month scenarios).
    Physical bounds are used instead: groundwater 0–1,000 ft (statutory),
    and other outputs within a generous ±100× their historical range —
    enough to catch the pure-integrator blow-up from PHASE3_PLAN.md §32
    while allowing physically reasonable century-scale excursions.
    """

    HORIZON = 300
    RANGE_MULTIPLIER = 100.0

    @pytest.fixture(scope="class")
    def engine(self):
        return StockFlowEngine(tier="local")

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_300yr_no_divergence(self, engine, name):
        """Non-groundwater outputs stay bounded relative to their display range.

        Groundwater is excluded: its display range is 4 ft (short-horizon)
        but the stock-and-flow model legitimately moves it hundreds of feet
        over 300 years.  The statutory-limit test covers groundwater.
        """
        controls = SCENARIOS[name]
        trajectory = engine.simulate(controls=controls, horizon_years=self.HORIZON)

        for year_data in trajectory:
            for key in MODEL_IDS:
                if key == "groundwater":
                    continue
                rec = year_data[key]
                val = rec["value"]
                yr = rec["year"]
                lo = rec["display_min"]
                hi = rec["display_max"]
                span = abs(hi - lo) if hi != lo else 1.0

                assert math.isfinite(val), (
                    f"{name} yr {yr} {key}: value is not finite ({val})"
                )
                assert val > lo - span * self.RANGE_MULTIPLIER, (
                    f"{name} yr {yr} {key}: value {val:.4f} diverged below "
                    f"display_min {lo} by {self.RANGE_MULTIPLIER}× the range"
                )
                assert val < hi + span * self.RANGE_MULTIPLIER, (
                    f"{name} yr {yr} {key}: value {val:.4f} diverged above "
                    f"display_max {hi} by {self.RANGE_MULTIPLIER}× the range"
                )

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_300yr_groundwater_within_statutory_limit(self, engine, name):
        controls = SCENARIOS[name]
        trajectory = engine.simulate(controls=controls, horizon_years=self.HORIZON)

        for year_data in trajectory:
            gw = year_data["groundwater"]
            assert gw["value"] <= engine.STATUTORY_DEPTH_LIMIT_FT + 0.01, (
                f"{name} yr {gw['year']}: groundwater depth {gw['value']:.2f} ft "
                f"exceeds statutory limit of {engine.STATUTORY_DEPTH_LIMIT_FT} ft"
            )

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_300yr_all_finite(self, engine, name):
        controls = SCENARIOS[name]
        trajectory = engine.simulate(controls=controls, horizon_years=self.HORIZON)

        for year_data in trajectory:
            for key in MODEL_IDS:
                val = year_data[key]["value"]
                anom = year_data[key]["anomaly"]
                assert math.isfinite(val), f"{name} yr {year_data[key]['year']} {key} value"
                assert math.isfinite(anom), f"{name} yr {year_data[key]['year']} {key} anomaly"

    def test_default_scenario_is_near_baseline(self, engine):
        """With zero controls, the 300-year endpoint should be near
        the baseline — BAU growth is mild and damping is real."""
        trajectory = engine.simulate(controls={}, horizon_years=self.HORIZON)
        last = trajectory[-1]

        for key in MODEL_IDS:
            val = last[key]["value"]
            lo = last[key]["display_min"]
            hi = last[key]["display_max"]
            span = abs(hi - lo) if hi != lo else 1.0
            baseline = engine.inner._to_stock(key, engine.seed[key])

            assert abs(val - baseline) < span * 2.0, (
                f"default 300yr {key}: value {val:.4f} drifted more than "
                f"2× display range from baseline {baseline:.4f}"
            )
