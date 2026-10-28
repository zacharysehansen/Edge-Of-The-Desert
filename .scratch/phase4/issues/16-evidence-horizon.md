# 16 — Evidence horizon and `beyond_evidence` flag

**What to build:** Each output carries a declared evidence horizon: the length of the training record that supports it (NDVI ~24 years, streamflow ~46 years, wildfire ~40 years, nClimDiv ~131 years; the aquifer stock is a mass balance and is valid furthest). Uncertainty bands widen with a stated rule past the evidence horizon (e.g. linear widening proportional to years past the horizon). Past 3× an output's evidence horizon, the engine sets `beyond_evidence: true` in the output contract. The frontend and API surface this flag so the installation team can make it visible or audible.

**Blocked by:** 13 — Session state, 15 — Climate futures

**Status:** done

- [x] Each output has a declared `evidence_horizon_years` in the engine's output metadata
- [x] `band_low` and `band_high` widen past the evidence horizon with a stated, documented rule
- [x] `beyond_evidence` is set to `true` in the output contract when simulated time exceeds 3× the evidence horizon
- [x] The widening rule is documented (formula, not just code)
- [x] The frontend surfaces the `beyond_evidence` flag on output cards
- [x] A test verifies that bands at 2× the evidence horizon are wider than at 1×, and at 3× the flag flips

**Implementation notes (2026-09-23):**
- `engine/contract.py`: evidence horizons declared per output in `OUTPUT_META`:
  - groundwater: 200yr (mass balance, valid furthest)
  - grace: 131yr (nClimDiv record 1895–2026)
  - ndvi: 24yr (MODIS/Landsat record)
  - surface_water: 46yr (USGS gauge record)
  - wildfire: 40yr (fire record)
  - wildlife: 46yr (BBS route record, same as streamflow)
- Widening rule (documented in `_evidence_widening` docstring):
  ```
  widening = BAND_WIDENING_RATE × (display_max − display_min) × max(0, years_elapsed − evidence_horizon)
  ```
  where `BAND_WIDENING_RATE = 0.02` (2% of display range per year past horizon)
- `beyond_evidence = True` when `years_elapsed > evidence_horizon × 3.0`
- `output_record()` accepts `years_elapsed` param; `stock_flow.step()` passes `ns.year - START_YEAR`
- Every §8 output record now includes `evidence_horizon_years` and `beyond_evidence` fields
- The Session server (`engine/server.py`) carries both fields in tick outputs; the installation team's projection frontend consumes them
- `test_evidence_horizon.py`: 7 tests — band widening, no widening before horizon, flag at 3×, declared horizons, integration with actual engine trajectories
- All 30 tests pass (16 gates + 7 perceptual + 7 evidence).
