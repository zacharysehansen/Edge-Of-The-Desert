# 15 — Climate futures and BAU reference

**What to build:** The engine accepts a climate-future selector with three modes: `hold` (repeat the current climate indefinitely), `observed_trend` (temperature as a mean shift from the nClimDiv 1895–2026 fitted trend; precipitation as widening variance on a flat mean), and `hot_dry` (an aggressive warming scenario). Variability is stochastic, block-resampled from the observed record and warm-shifted, with a fixed seed per session for reproducibility. Each output card shows deviation from business-as-usual, sourced from the OEO population projection and CRSS depletion schedules parsed in ticket 14. The engine emits one seeded trace as the primary channel and an ensemble band alongside it, exposed in the API. The visual layer decides whether to render the band.

**Blocked by:** 10 — Equilibrium emulator, 14 — Parse boundary conditions

**Status:** done

- [x] Engine accepts a `climate_future` parameter: `hold`, `observed_trend`, `hot_dry`
- [x] `observed_trend` applies a temperature mean shift from the nClimDiv trend and widens precipitation variance
- [x] `hot_dry` applies an aggressive warming scenario with reduced precipitation
- [x] Variability is block-resampled from the observed record with a fixed seed per session
- [x] BAU reference trajectory is sourced from OEO (population) and CRSS (Mead/CAP)
- [x] Each output includes a `bau_value` field alongside the scenario value
- [x] Ensemble band (e.g. 10th–90th percentile over N seeds) is computed and exposed in the API
- [x] The same seed produces the same trace across runs

**Implementation notes (2026-09-23):**
- `engine/climate.py`: `ClimateFuture` class with `forcing(year)` returning (temp, precip, pdsi) offsets
- Temperature trend: +0.0137 °C/yr from nClimDiv 1895–2026 OLS fit
- Hot-dry: 2× warming (+0.027 °C/yr), declining precip (-0.003 mm/day/yr), declining PDSI (-0.02/yr)
- Precipitation variance widens at 30%/century (observed) or 50%/century (hot-dry)
- Block resampling: 10-year blocks from detrended nClimDiv annual residuals, via `numpy.random.default_rng(seed)`
- BAU Mead from CRSS: CAP depletion decline (1,512K → 1,335K AF, 2027→2041) mapped to Mead elevation offset via tier structure (15 ft per 192 KAF AZ combined shortage) → -13.85 ft by 2041, then flat
- `StockFlowEngine.simulate()` now accepts `climate_future`, `seed`, `ensemble_n` parameters
- BAU reference: same climate realisation with no user interventions; `bau_value` field in every output record
- Ensemble band: N additional seeds (default 20), 10th/90th percentile → `band_low`/`band_high`
- CLI: `python -m engine --climate-futures` runs all three modes + ensemble + reproducibility check
- All 16 gate tests pass. All 8 stock-flow scenarios STABLE over 100 years. Reproducibility PASS.
