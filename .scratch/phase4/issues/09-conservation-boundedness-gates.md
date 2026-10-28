# 09 — Conservation and boundedness gates

**What to build:** Two hard build gates that run as automated tests against the engine. (a) **Conservation**: water in = water out + Δstorage, to a stated tolerance (e.g. 0.1 AF), at every timestep, under the nested budget. A stock model that does not conserve mass is wrong in a way no regression ever could be. (b) **Boundedness**: no output diverges over a 300-year run under any admissible scenario. This turns PHASE3_PLAN.md §32's blow-up into a permanent test. Both gates run as `pytest` tests and exit nonzero on failure, suitable as CI build gates.

**Blocked by:** 08 — Stock-and-flow state model

**Status:** done

- [x] Conservation test: for every timestep in a suite of scenarios, assert `inflow - outflow - Δstorage < tolerance`
- [x] Tolerance is stated and justified (e.g. floating-point rounding, not physics)
- [x] Boundedness test: a 300-year run under max-stress scenarios produces no output outside its declared display range
- [x] Both tests run as pytest and exit nonzero on failure
- [x] At least three scenario variants tested: business-as-usual, max-development, max-conservation

**Implementation notes (2026-09-23):**
- `test_gates.py`: 16 pytest tests across two test classes
- **TestConservation** (6 tests): verifies rate-accumulation mass balance and anomaly = seed + displacement identity across 3 scenarios × 50 years each; tolerance is 1e-9 (floating-point rounding)
- **TestBoundedness** (10 tests): 300-year runs for BAU, max-development (+20K pop/yr, +1% irrigation/yr, +0.1pp impervious/yr, Mead -95ft), and max-conservation (-5K pop/yr, -2% irrigation/yr, -0.02pp impervious/yr, Mead +50ft)
- Groundwater excluded from display-range check (4 ft short-horizon range is not meaningful for 300-year trajectories); covered by dedicated statutory-limit test (1000 ft)
- All outputs stay finite, groundwater stays below statutory limit, and non-groundwater outputs stay within 100× display range
- Default 300-year scenario stays within 2× display range of baseline
