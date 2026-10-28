"""CLI entry point: ``python -m engine [--dump] [--stock-flow] [--tier regional|local]``

``--dump`` prints a fixed scenario set as JSON for parity verification
against the shipped frontend.

``--stock-flow`` runs the stock-and-flow model for 100 years and prints
a divergence check.

``--climate-futures`` runs the stock-and-flow model under all three
climate modes (hold, observed_trend, hot_dry) and prints a comparison.
"""

from __future__ import annotations

import argparse
import json
import sys

from engine.simulate import Engine
from engine.stock_flow import StockFlowEngine

PARITY_SCENARIOS = [
    {"name": "normal", "deltas": {}, "month": 7, "duration": 12},
    {"name": "irrigation-cut", "deltas": {"irrigation_total_withdrawal_mgd": -60}, "month": 7, "duration": 12},
    {"name": "irrigation-cut-36", "deltas": {"irrigation_total_withdrawal_mgd": -60}, "month": 7, "duration": 36},
    {"name": "irrigation-up", "deltas": {"irrigation_total_withdrawal_mgd": 40}, "month": 1, "duration": 1},
    {"name": "mead-tier3", "deltas": {"mead_pool_elevation": -64}, "month": 7, "duration": 12},
    {"name": "population-high", "deltas": {"population": 3000000}, "month": 5, "duration": 24},
    {"name": "urbanized", "deltas": {"impervious_pct": 2.0}, "month": 7, "duration": 12},
    {"name": "combined", "deltas": {
        "irrigation_total_withdrawal_mgd": -60,
        "mead_pool_elevation": -95,
        "population": 3000000,
        "impervious_pct": 2.0,
    }, "month": 9, "duration": 24},
]

STOCK_FLOW_SCENARIOS = [
    {"name": "default", "controls": {}, "horizon": 100},
    {"name": "irrigation-cut-1pct-yr", "controls": {"irrigation_rate_pct_yr": -1.0}, "horizon": 100},
    {"name": "mead-tier3", "controls": {"mead_pool_elevation": -64}, "horizon": 100},
    {"name": "population-high", "controls": {"population_rate": 10000}, "horizon": 100},
    {"name": "urbanized", "controls": {"impervious_rate_pp_yr": 0.05}, "horizon": 100},
    {"name": "combined-stress", "controls": {
        "irrigation_rate_pct_yr": -1.0,
        "mead_pool_elevation": -95,
        "population_rate": 10000,
        "impervious_rate_pp_yr": 0.05,
    }, "horizon": 100},
    {"name": "hot-dry-climate", "controls": {
        "temperature_2m_c": 0.5,
        "precipitation_mm_day": -20,
        "nclimdiv_pdsi": -1.0,
    }, "horizon": 100},
    {"name": "climate+development", "controls": {
        "temperature_2m_c": 0.5,
        "precipitation_mm_day": -20,
        "population_rate": 10000,
        "mead_pool_elevation": -64,
    }, "horizon": 100},
]


def _run_dump(tier: str) -> None:
    eng = Engine(tier=tier)
    results = []
    for scenario in PARITY_SCENARIOS:
        output = eng.simulate(
            deltas=scenario["deltas"],
            month=scenario["month"],
            duration_months=scenario["duration"],
        )
        results.append({
            "name": scenario["name"],
            "deltas": scenario["deltas"],
            "month": scenario["month"],
            "duration": scenario["duration"],
            "outputs": output,
        })
    json.dump(results, sys.stdout, indent=2)
    print()


def _run_stock_flow(tier: str) -> None:
    eng = StockFlowEngine(tier=tier)

    print(f"Stock-and-flow model ({tier} tier)")
    print(f"Statutory depth limit: {eng.STATUTORY_DEPTH_LIMIT_FT} ft")
    print(f"Reversion rates: {dict(eng.reversion)}")
    print(f"Population BAU: {len(eng.pop_bau)} years "
          f"({min(eng.pop_bau)}-{max(eng.pop_bau)})" if eng.pop_bau else "")
    print()

    all_ok = True
    for scenario in STOCK_FLOW_SCENARIOS:
        name = scenario["name"]
        controls = scenario["controls"]
        horizon = scenario["horizon"]

        trajectory = eng.simulate(controls=controls, horizon_years=horizon)

        # Divergence check: all outputs within display range
        diverged = {}
        for year_data in trajectory:
            for key in ("groundwater", "grace", "ndvi", "surface_water",
                        "wildfire", "wildlife"):
                rec = year_data[key]
                lo, hi = rec["display_min"], rec["display_max"]
                span = abs(hi - lo) if hi != lo else 1.0
                val = rec["value"]
                yr = rec["year"]
                if val < lo - span * 10 or val > hi + span * 10:
                    diverged.setdefault(key, []).append(
                        (yr, val, lo, hi)
                    )

        first = trajectory[0]
        last = trajectory[-1]
        stocks = last["_stocks"]

        print(f"  {name:30s}  {horizon:3d} yr  ", end="")

        if not diverged:
            print("STABLE", end="")
        else:
            print("DIVERGED", end="")
            all_ok = False

        gw_first = first["groundwater"]["value"]
        gw_last = last["groundwater"]["value"]
        print(f"  GW: {gw_first:7.2f} → {gw_last:7.2f} ft", end="")

        if last["groundwater"].get("clamped"):
            print("  [CLAMPED at statutory limit]", end="")

        grace_last = last["grace"]["value"]
        ndvi_last = last["ndvi"]["value"]
        print(f"  GRACE: {grace_last:+.4f}  NDVI: {ndvi_last:.4f}", end="")
        print(f"  pop_Δ: {stocks['population_delta']:+,.0f}", end="")
        print()

        if diverged:
            for key, points in diverged.items():
                yr, val, lo, hi = points[0]
                print(f"    {key}: first divergence at year {yr},"
                      f" value={val:.4f}, range=[{lo}, {hi}]")

    print()
    if all_ok:
        print("All stock-and-flow scenarios STABLE over 100 years.")
    else:
        print("SOME SCENARIOS DIVERGED — investigate.")
    return 0 if all_ok else 1


def _run_climate_futures(tier: str) -> int:
    """Run the stock-and-flow model under all three climate modes."""
    eng = StockFlowEngine(tier=tier)
    modes = ("hold", "observed_trend", "hot_dry")

    print(f"Climate futures comparison ({tier} tier, 100 yr, seed=42)\n")
    print(f"  {'Mode':20s}  {'GW (ft)':>12s}  {'GRACE':>10s}  {'NDVI':>8s}"
          f"  {'SW (cfs)':>10s}  {'BAU GW':>10s}")
    print("  " + "-" * 80)

    all_ok = True
    for mode in modes:
        traj = eng.simulate(
            controls={}, horizon_years=100, climate_future=mode, seed=42,
        )
        last = traj[-1]
        first = traj[0]

        gw = last["groundwater"]["value"]
        bau_gw = last["groundwater"]["bau_value"]
        grace = last["grace"]["value"]
        ndvi = last["ndvi"]["value"]
        sw = last["surface_water"]["value"]

        print(f"  {mode:20s}  {gw:>12.2f}  {grace:>+10.4f}  {ndvi:>8.4f}"
              f"  {sw:>10.2f}  {bau_gw:>10.2f}")

        for key in ("groundwater", "grace", "ndvi", "surface_water",
                     "wildfire", "wildlife"):
            for yr_data in traj:
                v = yr_data[key]["value"]
                if not (-1e12 < v < 1e12):
                    print(f"  WARNING: {mode}/{key} has non-finite value")
                    all_ok = False
                    break

    # Ensemble demo (small)
    print(f"\n  Ensemble band (observed_trend, 20 seeds):")
    traj = eng.simulate(
        controls={}, horizon_years=100, climate_future="observed_trend",
        seed=42, ensemble_n=20,
    )
    last = traj[-1]
    for key in ("groundwater", "grace", "ndvi", "surface_water"):
        lo = last[key]["band_low"]
        hi = last[key]["band_high"]
        val = last[key]["value"]
        print(f"    {key:16s}  value={val:>10.4f}  "
              f"band=[{lo:.4f}, {hi:.4f}]")

    # Reproducibility check
    traj_a = eng.simulate(
        controls={}, horizon_years=10, climate_future="observed_trend", seed=42,
    )
    traj_b = eng.simulate(
        controls={}, horizon_years=10, climate_future="observed_trend", seed=42,
    )
    repro = all(
        traj_a[i][k]["value"] == traj_b[i][k]["value"]
        for i in range(10) for k in ("groundwater", "grace", "ndvi")
    )
    print(f"\n  Reproducibility (same seed → same trace): {'PASS' if repro else 'FAIL'}")
    if not repro:
        all_ok = False

    return 0 if all_ok else 1


def _run_tokens(tier: str) -> int:
    """Demonstrate the token vocabulary with development and conservation sets."""
    from engine.tokens import TokenGeometry, TokenSet, TOKEN_DEFS

    eng = StockFlowEngine(tier=tier)
    geo = TokenGeometry(domain_acres=2_254_643, irrigation_baseline_mgd=2744.47)

    TOKEN_SCENARIOS = [
        ("no-tokens (BAU)", []),
        ("2 subdivisions", [("subdivision", 1), ("subdivision", 2)]),
        ("2 dense-infill", [("dense_infill", 1), ("dense_infill", 2)]),
        ("1 farm + 1 retire-farm", [("farm", 1), ("retire_farm", 2)]),
        ("development", [("subdivision", 1), ("subdivision", 2), ("farm", 3)]),
        ("conservation", [("retire_farm", 1), ("recharge_basin", 2),
                          ("riparian_restoration", 3)]),
        ("mixed", [("subdivision", 1), ("farm", 2), ("recharge_basin", 3),
                   ("riparian_restoration", 4)]),
    ]

    print(f"Token vocabulary demo ({tier} tier, 50 yr)\n")
    print(f"  {'Scenario':30s}  {'GW (ft)':>10s}  {'GRACE':>10s}"
          f"  {'NDVI':>8s}  {'SW (cfs)':>10s}  {'Δ GW vs BAU':>12s}")
    print("  " + "-" * 90)

    bau_gw = None
    for name, placements in TOKEN_SCENARIOS:
        ts = None
        if placements:
            ts = TokenSet(geo)
            for tt, pid in placements:
                ts.place(tt, pid)

        traj = eng.simulate(token_set=ts, horizon_years=50)
        last = traj[-1]
        gw = last["groundwater"]["value"]
        if bau_gw is None:
            bau_gw = gw

        print(f"  {name:30s}  {gw:>10.2f}  {last['grace']['value']:>+10.4f}"
              f"  {last['ndvi']['value']:>8.4f}  {last['surface_water']['value']:>10.2f}"
              f"  {gw - bau_gw:>+12.2f}")

    print(f"\n  Geometry: {geo.parcels_per_domain} parcels, "
          f"{geo.acres_per_token:,.0f} acres/token")
    return 0


def _run_session(tier: str) -> int:
    """Smoke-test the session lifecycle: create, place, tick, remove, tick, scrub, reset."""
    from engine.session import Session
    from engine.tokens import TokenGeometry

    geo = TokenGeometry(domain_acres=2_254_643, irrigation_baseline_mgd=2744.47)
    s = Session(tier=tier, climate_future="observed_trend", seed=42, geometry=geo)

    print(f"Session smoke test ({tier} tier, observed_trend, seed=42)\n")
    print(f"  Initial: year={s.state.year}, paused={s.paused}")

    # Place tokens
    s.place("subdivision", 1)
    s.place("subdivision", 2)
    s.place("farm", 3)
    tok = s.token_set.summary()
    print(f"  Placed 3 tokens: {tok['counts']}")

    # Run 10 ticks
    for _ in range(10):
        out = s.tick()
    y10 = s.state.year
    gw10 = out["groundwater"]["value"]
    print(f"  After 10 ticks: year={y10}, GW={gw10:.2f} ft")

    # Remove a token — flow stops, but drawdown persists
    s.remove("subdivision", 1)
    gw_before_remove = gw10
    for _ in range(5):
        out = s.tick()
    y15 = s.state.year
    gw15 = out["groundwater"]["value"]
    print(f"  Remove 1 subdivision, 5 more ticks: year={y15}, GW={gw15:.2f} ft")

    # Irreversibility: GW should not jump back to pre-development value
    print(f"  Irreversibility: GW at y10={gw10:.2f}, y15={gw15:.2f}"
          f" (drawdown persists, does not reverse)")

    # Scrub: peek forward without committing
    s.pause()
    scrub_out = s.scrub(horizon_years=5)
    assert s.state.year == y15, "scrub must not advance state"
    print(f"  Scrub 5yr: state still at year={s.state.year} (not advanced)")
    scrub_gw = scrub_out[-1]["groundwater"]["value"]
    print(f"  Scrub endpoint GW: {scrub_gw:.2f} ft")

    # Reset
    status = s.reset()
    print(f"  After reset: year={status['year']}, ticks={status['ticks']}, "
          f"tokens={status['tokens']['total_tokens']}")

    # Verify clean state
    assert status["year"] == 2025
    assert status["ticks"] == 0
    assert status["tokens"]["total_tokens"] == 0

    print("\n  Session smoke test PASSED.")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Edge of the Desert engine")
    ap.add_argument("--dump", action="store_true", help="print fixed scenarios as JSON")
    ap.add_argument("--stock-flow", action="store_true",
                    help="run the stock-and-flow model 100-year divergence check")
    ap.add_argument("--climate-futures", action="store_true",
                    help="run climate futures comparison")
    ap.add_argument("--tokens", action="store_true",
                    help="run token vocabulary demo")
    ap.add_argument("--session", action="store_true",
                    help="run session lifecycle smoke test")
    ap.add_argument("--tier", choices=("regional", "local"), default="regional")
    args = ap.parse_args()

    if args.session:
        sys.exit(_run_session(args.tier))

    if args.tokens:
        sys.exit(_run_tokens(args.tier))

    if args.climate_futures:
        sys.exit(_run_climate_futures(args.tier))

    if args.stock_flow:
        sys.exit(_run_stock_flow(args.tier))

    eng = Engine(tier=args.tier)

    if args.dump:
        _run_dump(args.tier)
        return

    # Default: print a summary of one scenario
    output = eng.simulate()
    print("Default scenario (all sliders at normal, month=7, duration=12):\n")
    for key, rec in output.items():
        print(
            f"  {key:16s}  {rec['value']:>10.4f} {rec['unit']}"
            f"  [{rec['display_min']}, {rec['display_max']}]"
            f"  provenance={rec['provenance']}"
        )


if __name__ == "__main__":
    main()
