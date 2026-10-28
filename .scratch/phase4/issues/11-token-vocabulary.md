# 11 — Token vocabulary — engine contract for `place(land_use, parcel)`

**What to build:** The engine accepts `place(token_type, parcel_id)` as its primary input contract, where `token_type` is one of the six tokens from LAND_USE_TOKENS.md: `subdivision`, `dense_infill`, `farm`, `retire_farm`, `recharge_basin`, `riparian_restoration`. Each token placement is converted to the appropriate set of flow deltas using the token's physical definition: a subdivision adds pumping, paving, and population; a recharge basin adds inflow to the aquifer stock; etc. The conversion uses the open geometry parameters (`parcels_per_domain`, `acres_per_token`, `token_intensity`) which are carried as explicit parameters until the installation team answers them. `impervious_pct` becomes derived from the token set, not a parallel slider. The slider interface remains as a fallback for headless testing.

**Blocked by:** 03 — Local denominators, 08 — Stock-and-flow state model

**Status:** done

- [x] Engine exposes `place(token_type, parcel_id)` and `remove(token_type, parcel_id)`
- [x] All six token types are implemented with their physical conversions to flow deltas
- [x] Every token has its opposing partner: subdivision↔dense_infill, farm↔retire_farm, recharge_basin↔any pumping
- [x] Geometry parameters (`parcels_per_domain`, `acres_per_token`) are configurable, not hard-coded
- [x] `impervious_pct` is computed from the current token set, not independently controlled
- [x] Slider fallback remains functional for headless testing
- [x] Token placement inside the local domain affects the local tier; outside does not affect local

**Implementation notes (2026-09-23):**
- `engine/tokens.py`: `TokenGeometry`, `TokenSet`, `TOKEN_DEFS` with physical conversion functions
- Six token types with per-acre intensities: people, impervious, irrigation, recharge, direct flow
- `TokenSet.place()` / `.remove()` with `to_slider_deltas()` producing aggregate slider deltas
- Geometry defaults: 100 parcels over 2.25M-acre domain = 22,546 acres/token (open parameter)
- Physical conversions:
  - Subdivision: 7.5 people/dev-acre × 0.5 dev fraction + 35% impervious
  - Dense infill: 37.5 people/dev-acre × 0.1 dev fraction + 70% impervious (same people, 1/5 land)
  - Farm: 3.5 AF/acre/yr irrigation on 80% of token area
  - Recharge basin: 30 AF/acre/yr engineered infiltration on 10% of token
  - Riparian restoration: 5 AF/acre/yr recharge + 0.005 cfs/dev-acre direct streamflow
- Recharge modeled as negative irrigation equivalent (same storage balance)
- Riparian restoration's direct flow added via `_flow_cfs_direct` control key → `flow_to_log_anomaly`
- Token deltas applied as initial stock offsets (population, irrigation) with impervious derived each year
- `StockFlowEngine.simulate(token_set=...)` passes token deltas through trajectory runner
- CLI: `python -m engine --tokens` runs 7 token scenarios including development, conservation, mixed
- Farm + retire_farm cancel exactly. Conservation scenario improves groundwater -1.15 ft vs BAU.
- All 16 gate tests pass. All 8 stock-flow scenarios STABLE.
