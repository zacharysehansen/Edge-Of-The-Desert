# 12 — Perceptual gate — the Phase 4 ship gate

**What to build:** A test that asserts: a single token placed anywhere in the domain moves at least two outputs by ≥2% of that output's declared display range within 5 simulated years. Every token type must pass. This replaces the Phase 3 §7 criterion ("≥5 score points across the lever's full range at 12 months") as the ship gate. The old criterion is kept as a reported diagnostic but is no longer a gate. Runs as a pytest test against the engine.

**Blocked by:** 11 — Token vocabulary, 09 — Conservation and boundedness gates

**Status:** done

- [x] For each of the six token types, place one token at every parcel and run a 5-year simulation
- [x] Assert that at least two outputs move by ≥2% of their declared `display_max - display_min`
- [x] Every token type passes the gate
- [x] The test reports which outputs moved and by how much for each token type
- [x] The old §7 criterion is still computed and reported but does not gate
- [x] Test runs as pytest and exits nonzero on failure

**Implementation notes (2026-09-23):**
- `test_perceptual_gate.py`: pytest test with `TestPerceptualGate` and `TestPhase3DiagnosticReport`
- All 6 token types pass (≥2 outputs moved ≥2% of display range in 5 years):
  - subdivision: 2 outputs (groundwater=17.3%, surface_water=3.7%)
  - dense_infill: 2 outputs (groundwater=17.3%, surface_water=2.9%)
  - farm: 3 outputs (groundwater=89.4%, grace=6.4%, surface_water=2.9%)
  - retire_farm: 3 outputs (groundwater=89.4%, grace=6.4%, surface_water=2.9%)
  - recharge_basin: 3 outputs (groundwater=95.8%, grace=6.9%, surface_water=3.1%)
  - riparian_restoration: 4 outputs (groundwater=31.9%, surface_water=8.8%, wildlife=2.8%, grace=2.3%)
- Phase 3 §7 diagnostic computed and reported but does not gate
- 7 tests, all pass in <1s
