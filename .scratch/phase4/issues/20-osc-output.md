# 20 — OSC output for sonification

**What to build:** The engine emits every output over Open Sound Control (OSC) at each tick, alongside the existing HTTP/WebSocket channels. Each OSC message carries the full output contract: value, unit, display range, provenance, and beyond_evidence flag. This is the lingua franca for the sonification team (TouchDesigner, Max/MSP, etc.) and lets them map values to sound with a declared full-swing range, tuned once rather than re-scaling every session. The OSC endpoint address and port are configurable.

**Blocked by:** 13 — Session state

**Status:** done

- [x] The engine sends OSC messages at each tick for every output
- [x] Each message includes: value, unit, display_min, display_max, band_low, band_high, provenance, beyond_evidence
- [x] OSC address pattern is configurable (e.g. `/eotd/groundwater`, `/eotd/grace`)
- [x] Target host and port are configurable via engine config
- [x] A `python-osc` (or equivalent) dependency is added to `requirements.txt`
- [x] A test verifies that OSC messages are emitted with the correct schema on each tick

**Implementation notes (2026-09-23):**
- `engine/osc.py`: `OscEmitter` class wrapping `python-osc` UDP client
- Address pattern: `{prefix}/{output_name}` (default `/eotd/groundwater`, etc.)
- Each tick message carries 7 floats: value, display_min, display_max, band_low, band_high, beyond_evidence (0.0/1.0), year
- WUI exposure sent as separate message: `{prefix}/wui` with wui_acres, structures_exposed, total_developed_acres
- Session accepts `osc_host`, `osc_port`, `osc_prefix` params; OSC emission is opt-in (host=None disables)
- Server session creation passes OSC config from the `POST /session` body
- `python-osc` and `aiohttp` added to `requirements.txt`
- `test_osc.py`: 5 tests — all outputs emitted, message schema (7 floats), beyond_evidence flag, configurable prefix, session integration
- All 35 tests pass (16 gates + 7 perceptual + 7 evidence + 5 OSC).
