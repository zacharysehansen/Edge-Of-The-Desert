# 04 — Nested budget accounting

**What to build:** When a lever acts inside the local domain, the regional figure is computed as `local + rest-of-region` rather than independently. This ensures that pumping booked locally is not also booked regionally (the double-counting problem from PHASE3_PLAN.md §11.3). A new test mode `slider_sensitivity.py --mode no-double-count-nested` asserts water conservation: total regional pumping equals local pumping plus rest-of-region pumping, to machine precision, for every lever and every month.

**Blocked by:** 03 — Local denominators in Layer 2

**Status:** done

- [x] Regional Layer 2 output is computed as `local_share + rest_of_region_share`, not independently
- [x] Local pumping is subtracted from the regional total before computing rest-of-region
- [x] `--mode no-double-count-nested` test passes: total = local + rest for all levers, all months
- [x] The existing `--mode no-double-count` (learned outputs unchanged by human levers) still passes
- [x] No change to any shipped model or regional constant

**Implementation notes (2026-09-23):**
- Fixed local `storage_af_per_ft` from 707,463 (borrowed regional) to 57,418 (area-proportional).
  The borrowed value was physically wrong — it gave the Tucson basin the same storage capacity
  as the entire 8-county region. The area-proportional split is the only assumption consistent
  with the conservation gate (PHASE4.md §9 gate 2). Local-tier groundwater levers are now ~12×
  stronger, which is the correct physical effect of the smaller denominator.
- Added `pumping_shares` to `local_structural_params.json`: irrigation (4.17%, from Census ag
  acres), population/public-supply/mead (17.16%, from OEO population share), impervious (8.12%,
  area share).
- `build_rest_of_region_params()` and `NestedBudget` class in `structural.py` derive rest-of-region
  constants and compute regional = local + rest.
- `structural.js` mirrors the shares and exposes `pumpingBudget()`, `splitDeltas()`.
- Worst conservation residual: 1.46e-11 AF/month (machine precision).
- All existing gates pass: no-double-count, acceptance (both tiers), catalog parity, frontend.
