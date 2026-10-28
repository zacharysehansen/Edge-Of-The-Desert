# 06 — Engine skeleton — Python package with the provenance schema

**What to build:** A new `engine/` Python package that is the single source of truth for inference. Exposes a stateless core function `simulate(scenario, horizon, seed) -> trajectory` where each output at each timestep carries the output contract from PHASE4.md §8: `value`, `unit`, `display_min`, `display_max`, `band_low`, `band_high`, `provenance` (measured | modelled | declared | extrapolated), and `beyond_evidence` (bool). The engine wraps `onnxruntime` for the six shipped ONNX models, plus the Layer 2 structural arithmetic and Layer 3 mean-reversion integration currently split across `structural.js` and `slider_sensitivity.py`. A `python -m engine --dump` CLI confirms parity with the shipped frontend on a fixed scenario set.

**Blocked by:** 05 — Stock units

**Status:** done

- [x] `engine/` is a proper Python package with `__init__.py` and importable modules
- [x] `simulate()` accepts a scenario dict (slider deltas + month + duration) and returns a trajectory
- [x] Each output at each timestep is a dict matching the §8 contract (value, unit, display_min, display_max, band_low, band_high, provenance, beyond_evidence)
- [x] `provenance` is mandatory and set correctly for each output
- [x] ONNX inference matches the shipped `frontend/models.js` results on a fixed scenario set
- [x] Layer 2 and Layer 3 arithmetic match the shipped `structural.js` results
- [x] `python -m engine --dump` prints fixed-scenario output; parity verified at 0.00e+00 max diff

**Implementation notes (2026-09-23):**
- `engine/__init__.py`: exports `simulate()` as the public API
- `engine/contract.py`: §8 output record schema with `output_record()` builder
- `engine/models.py`: ONNX model loading (`ModelSet`), feature catalog (`Catalog`),
  extracted from slider_sensitivity.py's Runner
- `engine/simulate.py`: `Engine` class wrapping all three layers; `simulate()` module-level
  function with lazy engine caching; stock-unit conversion from anomaly space
- `engine/__main__.py`: CLI with `--dump` for parity verification, `--tier` for local/regional
- Parity: 0.00e+00 max absolute difference across 8 scenarios × 6 models vs Runner
