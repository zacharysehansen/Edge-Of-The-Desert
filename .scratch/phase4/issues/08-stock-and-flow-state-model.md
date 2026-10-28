# 08 — Stock-and-flow state model — aquifer and Mead as stocks

**What to build:** The engine gains real stock variables: aquifer storage (acre-feet), Mead pool storage, paved acres, population, and irrigated acres. Controls set flows: pumping rate, recharge rate, paving rate, population growth rate. The engine steps annually; Layer 1 is evaluated once per simulated year for that year's climate forcing, never iterated month-to-month. The existing `reversion_per_month` restoring forces (grace 0.0386, groundwater 0.0157, ndvi 0.2221, surface water 0.3511) are incorporated as the physical damping on each stock. The aquifer stock is bounded by the statutory 1,000 ft limit from A.A.C. R12-15-716(B)(2). This is the "spine" from PHASE4.md §4.2 course A.

**Blocked by:** 06 — Engine skeleton

**Status:** done

- [x] Aquifer storage is a real state variable in acre-feet, with flows (pumping out, recharge in) and the measured damping rate
- [x] Mead pool storage is a state variable with DCP shortage tiers driving flow reductions
- [x] Paved acres, population, and irrigated acres are state variables with rates set by controls
- [x] The engine steps annually; Layer 1 evaluates each year's climate once, not iteratively
- [x] The aquifer stock respects the 1,000 ft statutory bound (Tucson AMA)
- [x] Each stock's restoring force uses the measured `reversion_per_month` values
- [x] A 100-year default scenario runs without divergence

**Implementation notes (2026-09-23):**
- `engine/stock_flow.py`: `StockFlowEngine` class with annual stepping via `step()` and `simulate()`
- `Stocks` dataclass tracks five slider-equivalent deltas + damped rate accumulations per model output
- Structural forcing separated into rate levers (accumulated with annual damping `(1-λ)^12`) and level levers (recomputed each year from current stocks)
- Population BAU from OEO medium series (`pima_population_oeo.csv`); zero growth beyond 2060
- Aquifer bound enforced by clamping anomaly and adjusting rate accumulation
- `python -m engine --stock-flow --tier local`: 6 scenarios × 100 years, all STABLE
- Default scenario: GW barely moves (116.86 → 117.52 ft from BAU pop growth of +50K)
- Extreme irrigation cut (-1%/yr for 100 yr): aquifer recovers dramatically, stays bounded
- Extreme combined stress: all outputs remain within physical bounds
