# 13 — Session state — running clock and irreversibility

**What to build:** A stateful session wrapper over the engine's stateless `simulate()` core. Default mode is a running clock: time advances continuously at an adjustable rate, pausable. `tick()` advances one step. State is path-dependent and irreversible within a session — a well drawn down in simulated 2040 is still down in 2080 after the token is removed (removal stops the flow but does not undo the stock change). An explicit `reset()` returns to the initial condition. Sessions are the unit of state. The API exposes session lifecycle (create/tick/reset/destroy) over HTTP + WebSocket so the installation can drive it in real time.

**Blocked by:** 08 — Stock-and-flow state model, 11 — Token vocabulary

**Status:** done

- [x] Session create/tick/pause/reset/destroy lifecycle is implemented
- [x] `tick()` advances the stock model by one time step at the session's clock rate
- [x] Removing a token stops its flow contribution but does not undo past stock changes
- [x] Clock rate is adjustable (e.g. 1 simulated year per real second, configurable)
- [x] `reset()` returns all stocks to their initial-condition values
- [x] HTTP + WebSocket API exposes the full session lifecycle
- [x] A paused session allows scrubbing via a horizon parameter

**Implementation notes (2026-09-23):**
- `engine/session.py`: `Session` class wrapping `StockFlowEngine` + `TokenSet` + `ClimateFuture`
- Lifecycle: `Session()` → `place/remove` → `start()` → `tick()` → `pause()` → `scrub()` → `reset()`
- Token effects applied as control overlays (`_token_population`, `_token_irrigation`, `_token_impervious_pp`, `_flow_cfs_direct`) each tick
- Irreversibility: removing a token stops the overlay but `rate_acc` persists and decays at the measured reversion rates
- `scrub(horizon_years)`: simulates forward without advancing state; saves/restores `Stocks` and history length
- `engine/server.py`: aiohttp HTTP + WebSocket API
  - REST: POST `/session` (create), GET/DELETE `/session/:id`, POST `/session/:id/{tick,place,remove,start,pause,scrub,reset}`, PATCH `/session/:id/clock`
  - WS: `/session/:id/ws` streams tick outputs in real time; accepts JSON commands (`tick`, `place`, `remove`, `start`, `pause`, `reset`, `status`, `clock_rate`)
  - Running clock: async loop ticks at `1/clock_rate` seconds, broadcasts to all WS clients
  - `python -m engine.server --port 8765`
- CLI smoke test: `python -m engine --session` — create, place 3 tokens, tick 10yr, remove 1, tick 5yr (irreversibility verified), scrub 5yr (state unchanged), reset (clean)
- All 16 gate tests pass. All 8 stock-flow scenarios STABLE.
