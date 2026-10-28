# Phase 4 Report — The Installation Engine

## The problem

Phases 1–3 produced six regression models, a three-layer inference stack, and a browser
frontend that lets a visitor move sliders and watch the predicted environment respond. It
worked well for the question it answered: *what does a year of this policy look like?*

It could not answer the question the Tucson installation needs: **what happens over the
next century?** An art installation puts physical tokens on a table and asks the visitor
to watch a desert city evolve under the choices they make — population growth,
agricultural retirement, recharge basins, riparian restoration. That requires state that
accumulates, consequences that persist, and a time axis long enough that the aquifer runs
out, the evidence horizon of every model is crossed, and a visitor's own decisions come
back to haunt them.

The Phase 3 architecture could not do this. Its inference was stateless and short-horizon
(one month to three years). It iterated the learned residual models month-to-month, which
diverged past ~36 months — PHASE3_PLAN.md §32 measured the blow-up. It ran in the
browser, which was necessary when there was no server, but fragile: the JS reimplementation
of catalog arithmetic, feature engineering and structural response duplicated 1,400 lines
of Python, and every Phase 3 change required updating both. And it had no concept of a
physical token, a running clock, or a session that remembers what the visitor did.

Phase 4 replaces the short-horizon slider tool with a multi-century stock-and-flow engine,
a real-time session API, and a token vocabulary, while keeping the six trained models and
the structural layer intact.

---

## What was built

### The engine (`engine/`, 2,784 lines across 12 modules)

Phase 4 adds a new `engine/` package that becomes the single source of truth for all
inference.  It wraps the Phase 2 ONNX models (Layer 1), the Phase 3 structural arithmetic
(Layer 2), and a new stock-and-flow state model that replaces month-to-month residual
iteration with annual stepping and exponential damping.

| Module | Lines | Purpose |
|--------|-------|---------|
| `simulate.py` | 212 | Stateless three-layer stack (Layers 1–3); serves the slider frontend |
| `stock_flow.py` | 509 | Annual-stepping state model with damped accumulation |
| `equilibrium.py` | 225 | Polynomial emulator of the ONNX climate response surfaces |
| `climate.py` | 187 | Three climate futures (hold, observed trend, hot-dry) with block-resampled variability |
| `tokens.py` | 201 | Six land-use token types, geometry conversion to slider deltas |
| `session.py` | 190 | Stateful session: token placement, running clock, irreversibility |
| `contract.py` | 110 | §8 output contract with evidence-horizon band widening |
| `server.py` | 358 | aiohttp HTTP + WebSocket API (session + stateless endpoints) |
| `models.py` | 232 | ONNX model loading, feature catalog, prediction |
| `wui.py` | 80 | Wildland-urban interface exposure geometry |
| `osc.py` | 71 | OSC/UDP output for sonification (TouchDesigner / Max/MSP) |
| `__main__.py` | 375 | CLI for trajectory runs, equilibrium surface builds, server startup |

### The stock-and-flow model (ticket 08)

The core architecture change.  The Phase 3 residual iteration diverges because it
compounds the learned model's month-to-month error.  Phase 4 replaces it with a state
model whose stability is guaranteed by construction:

**Five stocks:**

| Stock | Units | Update rule |
|-------|-------|-------------|
| Population | people above baseline | BAU (OEO medium series for Pima County) + user rate |
| Irrigation | % change from baseline | Additive annual rate |
| Mead pool elevation | ft offset from baseline | Fixed offset (BAU from CRSS depletions) |
| Impervious cover | pp change from baseline | Additive rate or token-derived |
| Rate accumulation (per output) | anomaly units | Damped integral (see below) |

**Damped accumulation.** The measured `reversion_per_month` rates from Phase 3 supply
physical damping.  Each rate-driven structural response (pumping → well depth, irrigation
→ GRACE storage) accumulates under annual exponential decay:

```
rate_acc[t+1] = rate_acc[t] · (1−λ)¹² + (rate/λ) · (1 − (1−λ)¹²)
```

This is the closed-form annual integral of the monthly exponential.  At equilibrium it
converges to `rate/λ` — a finite steady-state set by the damping rate, not an unbounded
integral.

**Anomaly assembly.** Each output's anomaly at year *t* is:

```
anomaly = seed + climate_forcing + rate_acc + level_contributions + transfers
```

where `seed` is the 2025 baseline, `climate_forcing` comes from the equilibrium emulator
(not month-to-month iteration), `rate_acc` is the damped integral above, `level`
contributions are instantaneous (e.g., impervious cover → NDVI), and transfers carry
cross-output effects (surface water → wildlife via the riparian transfer edge).

**Statutory bound.** The Tucson AMA statutory well-depth limit (A.A.C. R12-15-716(B)(2),
1,000 ft below land surface) is enforced as a hard clamp.  When groundwater hits the
limit, the rate accumulation is adjusted downward and the stock pins at 1,000 ft.

**Stock-to-physical conversion.**  Anomalies are converted to stock units for display:
linear scaling for most outputs (`ref + anomaly × scale`), exponential for surface water
(`ref × exp(anomaly + seed)`) which preserves the log-discharge training target.

### Equilibrium emulator (ticket 10)

The ONNX models cannot be iterated month-to-month over centuries.  Instead, the emulator
sweeps them over a 9×9×7 grid of (temperature, precipitation, PDSI) states, fits a
degree-2 polynomial surface per model, and provides `equilibrium(climate) → anomaly`
in microseconds. The stock-and-flow engine relaxes toward this equilibrium at the
measured damping rates.

### Climate futures (ticket 15)

Three scenarios for multi-century runs:

| Mode | Temperature | Precipitation | PDSI |
|------|-------------|---------------|------|
| **hold** | Natural variability only | Natural variability | Natural variability |
| **observed_trend** | +0.0137 °C/yr (nClimDiv OLS 1895–2026) | Mean flat, variance widens at 0.3%/yr | Variance widens |
| **hot_dry** | +0.027 °C/yr (2× observed) | −0.003/yr, variance widens at 0.5%/yr | −0.020/yr, variance widens |

Variability is block-resampled from the detrended nClimDiv record (10-year blocks,
preserving decadal autocorrelation), seeded per session for reproducibility.

Lake Mead follows a BAU trajectory derived from CRSS CAP depletion projections: 15 ft
of pool decline per 192 KAF of combined Arizona shortage (the 1090→1075 ft tier step).

### Token vocabulary (tickets 11–12)

Six land-use tokens replace the abstract slider interface for the physical installation:

| Token | Opposite | Effect |
|-------|----------|--------|
| **Subdivision** | Dense infill | +7.5 people/dev acre, 35% impervious |
| **Dense infill** | Subdivision | +37.5 people/dev acre, 70% impervious, 1/5 the footprint |
| **Farm** | Retire farm | +3.5 AF/acre/yr irrigation |
| **Retire farm** | Farm | −3.5 AF/acre/yr irrigation |
| **Recharge basin** | — | +30 AF/acre/yr recharge |
| **Riparian restoration** | — | +5 AF/acre/yr recharge, +0.005 cfs/dev acre streamflow |

Each token converts to slider deltas through explicit geometry parameters
(`domain_acres`, `parcels_per_domain`, `token_intensity`) that the installation team
owns.  A perceptual gate (ticket 12) asserts that placing one token of each type produces
a visible change in at least one output — tested and passing for all six types.

### Session model (ticket 13)

A `Session` wraps the stock-and-flow engine with mutable state:

- **Lifecycle:** `create → place/remove → start → tick → pause → scrub → reset`
- **Running clock:** ticks at a configurable rate (real-time seconds per simulated year)
- **Irreversibility:** removing a token stops the flow but does not refund the accumulated
  drawdown.  `rate_acc` is path-dependent — the aquifer remembers.
- **Scrub:** simulate forward from the current state without committing (peek at consequences)
- **OSC output:** every tick optionally emits to TouchDesigner / Max/MSP via UDP

### Evidence horizon (ticket 16)

Every output declares the length of its training record:

| Output | Evidence horizon | Beyond-evidence at |
|--------|------------------|--------------------|
| Groundwater | 200 yr (well records from 1800s) | 600 yr |
| GRACE | 131 yr (includes nClimDiv back-extension) | 393 yr |
| Surface water | 46 yr (NWIS 1980–2025) | 138 yr |
| Wildlife | 46 yr (BBS 1968–2024, annual) | 138 yr |
| Wildfire | 40 yr (MTBS 1984–2023) | 120 yr |
| NDVI | 24 yr (MODIS 2002–2023) | 72 yr |

Past the evidence horizon, uncertainty bands widen linearly at 2% of the display range per
year.  Past 3× the horizon, a `beyond_evidence` flag fires — the installation can use this
to dim the output or change the sonification.  Over a 300-year run under max-development,
four of six outputs cross the beyond-evidence threshold.

### WUI exposure (ticket 17)

A geometric readout of wildland-urban interface risk.  Precomputed from 2023 NLCD at 30 m
resolution for the Tucson basin: **92.5% of developed area is within 1 km of burnable
fuel**.  In a desert city almost entirely surrounded by wildland, this is physically
unsurprising.  Each development token (subdivision, dense infill) reports how many of its
acres and estimated structures sit inside the WUI (at 2.53 persons per household, per
Census).

### Fire-ignition gradient (ticket 18)

An independent measurement, not a model input.  841 Arizona wildfires from MTBS FOD ×
NLCD 2023 impervious, testing whether ignitions cluster near development:

- **Result: REAL** — coefficient −0.585 (log odds per log-km), t = 13.1, 5/5 folds same sign
- **65× ignition density gradient**: 103 fires/km² near development vs. 1.6 fires/km² far
- Confirms WUI exposure is not theoretical — fires start where people are

### Server and frontend transition (tickets 06–07, 19)

The engine ships as an aiohttp server (`python -m engine.server`) with:

- **Stateless API** (`POST /api/simulate`, `POST /api/baseline`): serves the Phase 3 slider
  frontend, which now calls the Python engine instead of running ONNX in the browser
- **Session API**: full CRUD for session management, token placement, clock control, scrub,
  WUI queries, and WebSocket tick streaming
- **CORS middleware** for cross-origin development
- **Static file serving** from the repo root

The frontend transition (ticket 07) retired `catalog.js` (the JS feature-engineering
reimplementation), rewrote `models.js` as a thin API client (~117 lines replacing ~400),
and rewrote `structural.js` as a metadata re-export. Ticket 19 removed all CDN
dependencies (onnxruntime-web, Google Fonts) for fully offline operation.

### OSC output (ticket 20)

A `python-osc` UDP emitter for the sonification team.  Every tick sends one OSC message per
output with 7 floats (value, display_min, display_max, band_low, band_high, beyond_evidence,
year) plus a separate WUI message.  Configurable host, port, and address prefix (default
`/eotd`).

### Two-tier domain (tickets 01–03, 05)

Phase 4 adds a **local tier** (Tucson basin: HUC8 ∩ Pima County, ~9,124 km², ~8.1% of the
eight-county region) alongside the existing regional tier.  Local structural constants
(aquifer area, storage coefficient, population fraction) are re-derived from the local
boundary.  The stock-and-flow engine defaults to the local tier for installation sessions.

---

## How it performs

### Stability

The central requirement: **the engine does not blow up.**

| Scenario | Horizon | Time | Result |
|----------|---------|------|--------|
| BAU (zero controls) | 100 yr | 0.06 s | All outputs bounded, near baseline |
| BAU | 300 yr | ~0.08 s | All outputs bounded |
| Max development (+20k people/yr, +1 pp irrigation/yr, +0.1 pp impervious/yr, Mead −95 ft) | 300 yr | 0.10 s | All outputs bounded; groundwater clamps at 1,000 ft statutory limit |
| Max conservation (−5k people/yr, −2 pp irrigation/yr, Mead +50 ft) | 300 yr | ~0.08 s | All outputs bounded |

For comparison, the Phase 3 residual iteration diverged past ~36 months.  The damped
accumulation formula guarantees convergence to `rate/λ` for any finite rate input; the
statutory groundwater clamp prevents the aquifer depth from exceeding 1,000 ft even under
sustained maximum pumping.

### Physical reasonableness (BAU, 100-year endpoint at year 2125)

| Output | Value | Unit | Notes |
|--------|-------|------|-------|
| Groundwater | 117.5 | ft below land surface | Slight deepening from BAU population growth |
| GRACE | −0.092 | m water-equivalent anomaly | Slow depletion, consistent with the secular Arizona trend |
| NDVI | 0.216 | NDVI index | Marginally lower vegetation health (beyond evidence at year 2097) |
| Surface water | 95.9 | cfs | Reduced from the 197 cfs baseline as BAU growth takes effect |
| Wildfire | 0.007 | risk index | Near baseline under hold climate |
| Wildlife | 0.003 | log abundance anomaly | Near baseline |

### Stress test (max development, 300-year endpoint at year 2325)

| Output | Value | Unit | Notes |
|--------|-------|------|-------|
| Groundwater | 1,000.0 | ft | Clamped at statutory limit |
| GRACE | −3.050 | m anomaly | Severe regional depletion |
| NDVI | 0.220 | NDVI | Little change — impervious cover's NDVI effect is offset by the beyond-evidence regime |
| Surface water | 0.000 | cfs | Effectively zero flow |
| Wildfire | −0.035 | risk index | Below baseline (less vegetation to burn as the landscape dries) |
| Wildlife | −1.281 | log anomaly | Severe decline — ~72% reduction from baseline abundance |

Four of six outputs cross the beyond-evidence threshold under this scenario: NDVI (at
year 2097), surface water (at year 2163), wildfire (at year 2145), and wildlife (at year
2163).  Groundwater and GRACE, with their long evidence horizons (200 and 131 years), stay
within evidence.

### Test suite

**35 tests, all passing.**

| File | Tests | What it gates |
|------|-------|---------------|
| `test_gates.py` | 16 | Conservation: rate accumulation = damped formula at every step; anomaly = seed + displacement. Boundedness: no divergence over 300 yr under 3 scenarios; groundwater within statutory limit; all values finite; default scenario near baseline. |
| `test_perceptual_gate.py` | 7 | Every token type produces a perceptible change in at least one output |
| `test_evidence_horizon.py` | 7 | Band widening is correct before/after horizon; beyond_evidence flag fires at 3×; horizons declared for all outputs; integration test against stock-flow trajectory |
| `test_osc.py` | 5 | OSC messages have correct schema (7 floats per output); beyond_evidence flag propagates; configurable prefix; session integration |

---

## Architecture summary

```
                     ┌─────────────────────┐
                     │  Physical tokens     │
                     │  on table            │
                     └──────────┬───────────┘
                                │ place / remove
                     ┌──────────▼───────────┐
                     │  Session             │
                     │  tokens + clock +    │
                     │  irreversible state  │
                     └──────────┬───────────┘
                                │ tick (1 simulated year)
                     ┌──────────▼───────────┐
                     │  Stock-and-flow      │
                     │  engine              │
                     │                      │
                     │  stocks → deltas     │
                     │  structural rates    │◄── Layer 2 (human response)
                     │  damped accumulation │
                     │  + climate forcing   │◄── Equilibrium emulator (Layer 1)
                     │  + transfers         │
                     │  + statutory bound   │
                     │  → §8 output record  │
                     └──────────┬───────────┘
                                │
                    ┌───────────┼───────────┐
                    ▼           ▼           ▼
                  WebSocket   OSC/UDP    HTTP API
                  (real-time) (sonify)   (frontend)
```

The six ONNX models are never iterated.  They inform the equilibrium emulator's polynomial
surfaces, which the stock-and-flow engine queries for climate forcing.  The structural
layer (Layer 2) provides all human-lever response.  The damped accumulation provides all
temporal integration.  This separation is what makes multi-century projection stable.

---

## Tickets

All 20 Phase 4 tickets are done.

| # | Title | What it delivers |
|---|-------|------------------|
| 01 | Local domain boundary | HUC8 ∩ Pima mask, 9,124 km², 8.1% of region |
| 02 | Local structural constants | Re-derived aquifer area, storage, population fraction for the local tier |
| 03 | Local denominators (Layer 2) | Local-tier structural params with Pima-scaled coefficients |
| 04 | Nested budget | Regional↔local budget algebra and round-trip verification |
| 05 | Stock units | Display-unit conversion for all six outputs (linear and exponential) |
| 06 | Engine skeleton | `engine/` package with simulate, models, and CLI entry point |
| 07 | Retire JS reimplementation | `catalog.js` deleted; `models.js` → thin API client; `structural.js` → metadata only |
| 08 | Stock-and-flow state model | Annual stepping with damped accumulation, statutory bound, transfers |
| 09 | Conservation and boundedness gates | 16 parametric tests across 3 scenarios, 300-year horizon |
| 10 | Equilibrium emulator | Polynomial climate-response surfaces from the ONNX grid sweep |
| 11 | Token vocabulary | Six land-use token types with geometry-to-slider conversion |
| 12 | Perceptual gate | Every token type visibly moves at least one output |
| 13 | Session state and clock | Mutable session with lifecycle, scrub, irreversibility, and OSC |
| 14 | Parse boundary conditions | Slider-equivalent controls for the stock-and-flow step function |
| 15 | Climate futures (BAU) | Three climate modes with block-resampled variability + Mead BAU from CRSS |
| 16 | Evidence horizon | Per-output training-record length; band widening + beyond_evidence flag |
| 17 | WUI exposure | 92.5% of Tucson development within 1 km of burnable fuel |
| 18 | Fire-ignition measurement | REAL: 65× ignition density gradient near development (841 fires, t = 13.1) |
| 19 | Offline vendoring | All CDN dependencies removed; fully offline boot |
| 20 | OSC output | UDP messages for sonification team (TouchDesigner / Max/MSP) |

---

## Running the installation

```bash
# Install dependencies
pip install -r requirements.txt

# Start the engine server
python -m engine.server --port 8765

# Open the slider frontend
#   http://localhost:8765/frontend/index.html

# Or run a trajectory from the command line
python -m engine --trajectory --horizon 100 --climate hold

# Or start an interactive session with OSC output
python -m engine --session --osc-host 127.0.0.1 --osc-port 9000
```

The server provides both the Phase 3 slider interface (stateless `/api/simulate`) and the
Phase 4 session interface (stateful `/session/` endpoints + WebSocket).  Both run from the
same process.

---

## Known limitations

- **The equilibrium emulator is fit at one month (July).** A month-specific sweep would
  capture seasonal equilibria but was not needed for annual stepping.
- **Token geometry parameters are placeholders.** `domain_acres` (2,254,643),
  `parcels_per_domain` (100), and `token_intensity` (1.0) are open — the installation
  team sets them based on the physical table dimensions.
- **No fire-probability model.** WUI exposure and the ignition-gradient measurement are
  geometric and empirical respectively; they do not feed back into the wildfire model.
  The wildfire output is still the Phase 2 risk index from MTBS.
- **Climate variability is synthetic past the record.** Block resampling preserves the
  observed spectrum but cannot generate unprecedented events (megadrought, atmospheric-river
  regime shifts).  The installation communicates this via the evidence-horizon flag, not by
  fabricating tail risk.
- **The Mead BAU trajectory requires CRSS data.** Without `data/processed/projections/az_depletions_crss.csv`,
  Mead stays at the baseline offset throughout the run.
