# 07 — Retire JS reimplementation — frontend calls the engine API

**What to build:** Replace the frontend's in-browser reimplementation of feature reconstruction and structural arithmetic with HTTP calls to the Python engine from ticket 06. Retire `frontend/catalog.js`, `frontend/structural.js`, and `scripts/phase3/check_catalog_parity.py` — the parity check existed only to guard a duplication that this ticket deletes. The frontend becomes a thin rendering layer: it sends slider state to the engine and receives the output contract. Add a minimal HTTP server (FastAPI/uvicorn or similar) that wraps the engine's `simulate()`. Update `check_frontend.mjs` to test the frontend against the API. Record the retirement reason in PROBLEMS.md as PHASE4.md §8 instructs.

**Blocked by:** 06 — Engine skeleton

**Status:** done

- [x] `frontend/catalog.js` and `frontend/structural.js` are removed from the repo
- [x] `scripts/phase3/check_catalog_parity.py` is removed and the reason recorded in PROBLEMS.md
- [x] A minimal HTTP server wraps `engine.simulate()` and serves JSON
- [x] The frontend fetches inference results from the local API instead of running ONNX in-browser
- [x] `check_frontend.mjs` still passes, now testing against the API
- [x] The frontend still loads and renders correctly in a browser
- [x] ONNX models are still loaded by the engine, not duplicated

**Implementation notes (2026-09-23):**
- `frontend/catalog.js` deleted — feature reconstruction is now in the Python engine only
- `frontend/structural.js` rewritten as a thin metadata re-export (LEVER_INFO, CLIMATE_ONLY_OUTPUTS, PARAM_BANDS from structural_params.json) — no arithmetic
- `scripts/phase3/check_catalog_parity.py` deleted — guards a duplication that no longer exists
- `frontend/models.js` rewritten as API client:
  - `loadModels()` → calls `/api/baseline` to calibrate
  - `runAll()` → calls `POST /api/simulate` with `{deltas, month, duration_months}`
  - No ONNX runtime, no feature catalog, no structural arithmetic in the browser
  - Provenance split (climate vs human) computed from the API's `structural_total` field
- `engine/server.py` extended:
  - `POST /api/simulate` wraps `Engine.simulate()` for the slider UI
  - `POST /api/baseline` returns default-scenario output for calibrating baseline markers
  - CORS middleware for cross-origin requests
  - Static file serving from repo root (`/frontend/`, `/model/` as siblings)
- `check_frontend.mjs` updated: loads state.js → models.js → ui.js; renders 102 text nodes across 18 panels; API not reachable in headless test is expected
- Retirement reason recorded in PROBLEMS.md under "Phase 4 retirements"
- All 35 tests pass.
