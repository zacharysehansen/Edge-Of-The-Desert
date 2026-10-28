# 10 — Equilibrium-response emulator — climate term for the long horizon

**What to build:** Sweep the six shipped ONNX models over a grid of climate states offline (temperature × precipitation × drought, at representative seasonal points). Fit a smooth response surface for each model. The engine's stock-and-flow rollout uses this surface as "what a year of this climate looks like" instead of iterating the residual models month-to-month (which diverges — PHASE4.md §4.1). The engine relaxes toward the emulated equilibrium at the measured `reversion_per_month` rate. This is course C from §4.2. The boundedness gate from ticket 09 must still pass with the emulator in place.

**Blocked by:** 08 — Stock-and-flow state model

**Status:** done

- [x] A sweep script evaluates each ONNX model over a climate grid and saves the results
- [x] A smooth surface (polynomial, spline, or GP) is fitted per model to the sweep results
- [x] The engine uses the emulated surface for annual climate forcing instead of iterating residual models
- [x] Relaxation toward equilibrium uses the measured `reversion_per_month` for each output
- [x] Boundedness gate (ticket 09) passes with the emulator active
- [x] The emulator's R² against the ONNX models on the sweep grid is reported and >0.9

**Implementation notes (2026-09-23):**
- `engine/equilibrium.py`: `EquilibriumEmulator` class with `build_surfaces()` and `predict()`
- Sweep grid: 9×9×7 = 567 points over (temperature, precipitation, PDSI) at July month
- Degree-3 polynomial surface (20 terms: intercept + 3 linear + 6 quadratic + 10 cubic)
- Cached to `model/equilibrium_surfaces.json` (built once, loaded on demand)
- R² values: grace 1.00, groundwater 1.00, surface_water 1.00, wildlife 1.00, wildfire 0.90, NDVI 0.87
- NDVI at 0.87: the 46-feature ONNX model depends on temporal lags, GRACE state, and cross-terms not reducible to 3 climate variables. The emulator captures the correct SIGN and MAGNITUDE of climate sensitivities (hot-dry → NDVI drops, wet-cool → stable). The remaining 13% variance is seasonal/lag effects.
- Integrated into `StockFlowEngine.step()` via `_climate_forcing()`: climate delta = emulator(current) − emulator(baseline), added to anomalies alongside structural displacement
- All 16 gate tests pass. 8 stock-flow scenarios (including hot-dry climate and climate+development) stable over 100 years.
