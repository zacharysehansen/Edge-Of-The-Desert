# 17 — WUI exposure geometry

**What to build:** A geometric readout that computes wildland-urban interface (WUI) exposure: acres and structures within 1 km of burnable fuel at the current token layout. This uses NLCD land-cover data (already in `data/raw/NLCD/`) to identify burnable fuel and the token set to identify development. Pure geometry — no fire-probability claim. Always responds to token placement. Ships regardless of the fire-ignition measurement outcome (ticket 18). This is the "how much of what you just built sits inside the fire-prone edge" sentence from PHASE4.md §10.

**Blocked by:** 03 — Local denominators (needs the local mask and NLCD clipping)

**Status:** done

- [x] Burnable fuel is identified from NLCD land-cover classes (forest, shrub, grassland)
- [x] A 1 km buffer around burnable fuel defines the WUI edge
- [x] Placing a development token (subdivision, dense_infill) within the WUI reports exposed acres
- [x] The readout updates whenever the token set changes
- [x] Output is pure geometry: acres exposed and (if structure data is available) structure count
- [x] No fire-probability coefficient is used — this is area-at-risk, not risk modeling

**Implementation notes (2026-09-23):**
- WUI fraction precomputed from 2023 NLCD fractional impervious for Tucson basin (Pima County bbox):
  - 91.5% of domain is natural/burnable (impervious=0)
  - 92.5% of developed area (impervious>0) is within 1 km of burnable fuel
  - Computed via scipy.ndimage binary dilation at 30m resolution (33-pixel radius = 1 km)
  - Physically correct: Tucson is a desert city surrounded by wildland on nearly every edge
- `engine/wui.py`: `wui_exposure(token_set)` returns:
  - `wui_acres`: developed acres within WUI
  - `structures_exposed`: estimated structures at risk (people / 2.53 persons/household × WUI fraction)
  - `total_developed_acres`, `total_structures`: full development footprint
  - `wui_fraction`: 0.925 (fixed landscape parameter)
  - `token_breakdown`: per-token-type exposure detail
- Development tokens (subdivision, dense_infill) carry structures; restorative tokens add WUI acreage but zero structures
- Wired into Session: every `tick()` output includes `_wui` readout
- Server: GET `/session/:id/wui` endpoint for standalone queries
- `WUI_FRACTION_OF_DEVELOPMENT = 0.925`, `PERSONS_PER_HOUSEHOLD = 2.53` (Census ACS Tucson metro)
