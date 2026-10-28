"""Perceptual gate — PHASE4.md ticket 12.

The Phase 4 ship gate: a single token of every type must move at least
two outputs by ≥2% of that output's declared display range within 5
simulated years.  Replaces the Phase 3 §7 criterion.

    pytest test_perceptual_gate.py -v
"""

from __future__ import annotations

import pytest

from engine.models import MODEL_IDS
from engine.stock_flow import StockFlowEngine
from engine.tokens import TOKEN_DEFS, TokenGeometry, TokenSet

THRESHOLD_PCT = 2.0
MIN_MOVING_OUTPUTS = 2
HORIZON_YEARS = 5
PARCEL_ID = 0


@pytest.fixture(scope="module")
def engine():
    return StockFlowEngine(tier="local")


@pytest.fixture(scope="module")
def geometry():
    return TokenGeometry(domain_acres=2_254_643, irrigation_baseline_mgd=2744.47)


@pytest.fixture(scope="module")
def baseline(engine):
    """5-year BAU trajectory (no tokens)."""
    return engine.simulate(controls={}, horizon_years=HORIZON_YEARS)


def _display_range(rec: dict) -> float:
    return abs(rec["display_max"] - rec["display_min"]) or 1.0


class TestPerceptualGate:
    """Every token type must move ≥2 outputs by ≥2% of display range."""

    @pytest.mark.parametrize("token_type", list(TOKEN_DEFS))
    def test_token_perceptibility(
        self, engine, geometry, baseline, token_type,
    ):
        ts = TokenSet(geometry)
        ts.place(token_type, PARCEL_ID)
        traj = engine.simulate(token_set=ts, horizon_years=HORIZON_YEARS)

        moved: list[tuple[str, float]] = []
        for key in MODEL_IDS:
            bau_val = baseline[-1][key]["value"]
            tok_val = traj[-1][key]["value"]
            span = _display_range(baseline[-1][key])
            pct = abs(tok_val - bau_val) / span * 100

            if pct >= THRESHOLD_PCT:
                moved.append((key, pct))

        moved.sort(key=lambda x: -x[1])

        report = (
            f"{token_type}: {len(moved)} outputs moved ≥{THRESHOLD_PCT}%  "
            + "  ".join(f"{k}={p:.1f}%" for k, p in moved)
        )
        print(f"\n  {report}")

        assert len(moved) >= MIN_MOVING_OUTPUTS, (
            f"FAIL {token_type}: only {len(moved)} output(s) moved ≥{THRESHOLD_PCT}% "
            f"of display range (need {MIN_MOVING_OUTPUTS}). "
            + (f"Moved: {moved}" if moved else "None moved.")
        )


class TestPhase3DiagnosticReport:
    """Old Phase 3 §7 criterion: ≥5 score points across a lever's full range.

    Computed and reported as a diagnostic but no longer a gate.
    """

    def test_report_old_criterion(self, engine):
        from engine.simulate import Engine
        inner = Engine(tier="local")

        results = {}
        for lever in engine.params["levers"]:
            slider = lever["slider"]
            lo = lever.get("range_lo", 0)
            hi = lever.get("range_hi", 0)
            if lo == hi:
                continue

            baseline = inner.simulate(deltas={}, month=7, duration_months=12)
            scenario = inner.simulate(
                deltas={slider: hi - lo}, month=7, duration_months=12,
            )
            total_pts = 0
            for key in MODEL_IDS:
                bv = baseline[key]["value"]
                sv = scenario[key]["value"]
                span = _display_range(baseline[key])
                pts = abs(sv - bv) / span * 100
                total_pts += pts

            results[slider] = total_pts

        print("\n  Phase 3 §7 diagnostic (not a gate):")
        for slider, pts in sorted(results.items(), key=lambda x: -x[1]):
            print(f"    {slider:40s}  {pts:6.1f} score-pts")
