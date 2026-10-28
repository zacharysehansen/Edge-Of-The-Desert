"""Stateful session wrapper — PHASE4.md §6.

A running clock over the stateless stock-and-flow engine.  Token
placements and removals happen between ticks; the engine's rate
accumulations provide the irreversibility: removing a token stops the
flow but does not refill the aquifer.

    session = Session()
    session.place("subdivision", parcel_id=1)
    session.start()            # clock begins
    outputs = session.tick()   # one simulated year
    session.remove("subdivision", parcel_id=1)
    outputs = session.tick()   # flow stopped, drawdown persists
    session.reset()            # back to initial condition
"""

from __future__ import annotations

import time
from typing import Any

from engine.climate import ClimateFuture, mead_bau
from engine.osc import OscEmitter
from engine.stock_flow import StockFlowEngine
from engine.tokens import TokenGeometry, TokenSet
from engine.wui import wui_exposure


class Session:
    """A single interactive session over the stock-and-flow engine.

    Maintains mutable state (``Stocks``, ``TokenSet``, clock) that
    evolves tick-by-tick.  State is path-dependent within a session:
    accumulated rate effects are not reversed by token removal.
    """

    def __init__(
        self,
        tier: str = "local",
        climate_future: str = "hold",
        seed: int = 42,
        geometry: TokenGeometry | None = None,
        clock_rate: float = 1.0,
        month: int = 7,
        osc_host: str | None = None,
        osc_port: int = 9000,
        osc_prefix: str = "/eotd",
    ):
        self.engine = StockFlowEngine(tier=tier)
        self.geometry = geometry or TokenGeometry(
            domain_acres=2_254_643,
            irrigation_baseline_mgd=2744.47,
        )
        self.month = month
        self.seed = seed
        self.climate_mode = climate_future
        self.cf = ClimateFuture(mode=climate_future, seed=seed)
        self.mead_traj = mead_bau()
        self.clock_rate = clock_rate
        self.paused = True

        self.token_set = TokenSet(self.geometry)
        self.state = self.engine.initial_stocks()
        self.history: list[dict[str, Any]] = []
        self._created_at = time.monotonic()

        self.osc: OscEmitter | None = None
        if osc_host:
            self.osc = OscEmitter(host=osc_host, port=osc_port, prefix=osc_prefix)

    # ── token API ──────────────────────────────────────────────────────────

    def place(self, token_type: str, parcel_id: int) -> dict:
        """Place a token.  Returns current token summary."""
        self.token_set.place(token_type, parcel_id)
        return self.token_set.summary()

    def remove(self, token_type: str, parcel_id: int) -> dict:
        """Remove a token.  Stops the flow; does NOT undo past stock changes."""
        self.token_set.remove(token_type, parcel_id)
        return self.token_set.summary()

    # ── clock ──────────────────────────────────────────────────────────────

    def start(self) -> None:
        self.paused = False

    def pause(self) -> None:
        self.paused = True

    def set_clock_rate(self, rate: float) -> None:
        self.clock_rate = max(0.01, rate)

    # ── tick ───────────────────────────────────────────────────────────────

    def tick(self) -> dict[str, Any]:
        """Advance one simulated year.  Returns the §8 output records."""
        year = self.state.year + 1

        controls: dict[str, Any] = {}

        # Climate forcing
        t, p, d = self.cf.forcing(year)
        controls["temperature_2m_c"] = t
        controls["precipitation_mm_day"] = p
        controls["nclimdiv_pdsi"] = d

        # BAU Mead trajectory
        controls["mead_pool_elevation"] = self.mead_traj.get(year, 0.0)

        # Token effects as overlays (not initial stock offsets)
        tok = self.token_set.to_slider_deltas()
        if tok.get("population", 0.0):
            controls["_token_population"] = tok["population"]
        if tok.get("irrigation_total_withdrawal_mgd", 0.0):
            controls["_token_irrigation"] = tok[
                "irrigation_total_withdrawal_mgd"
            ]
        if tok.get("impervious_pct", 0.0):
            controls["_token_impervious_pp"] = tok["impervious_pct"]
        flow_cfs = tok.get("_flow_cfs", 0.0)
        if flow_cfs:
            controls["_flow_cfs_direct"] = flow_cfs

        self.state, outputs = self.engine.step(
            self.state, controls, self.month,
        )

        gw = outputs["groundwater"]["value"]
        outputs["_stocks"] = {
            "year": self.state.year,
            "population_delta": self.state.population,
            "irrigation_delta_pct": self.state.irrigation,
            "mead_delta_ft": self.state.mead,
            "impervious_delta_pp": self.state.impervious,
            "aquifer_depth_ft": gw,
            "aquifer_storage_af": (
                (self.engine.STATUTORY_DEPTH_LIMIT_FT - gw)
                * self.engine.storage_af_per_ft
            ),
        }
        outputs["_tokens"] = self.token_set.summary()
        outputs["_wui"] = wui_exposure(self.token_set)

        if self.osc:
            self.osc.send_tick(outputs)
            self.osc.send_wui(outputs["_wui"])

        self.history.append(outputs)
        return outputs

    # ── scrub ──────────────────────────────────────────────────────────────

    def scrub(self, horizon_years: int) -> list[dict[str, Any]]:
        """Simulate forward from the current state without advancing it.

        Useful when paused: see what happens over *horizon_years* with
        the current token set, without committing to those ticks.
        """
        saved = self.state.copy()
        hist_len = len(self.history)
        trajectory = []
        for _ in range(horizon_years):
            outputs = self.tick()
            trajectory.append(outputs)
        self.state = saved
        self.history = self.history[:hist_len]
        return trajectory

    # ── reset / status ─────────────────────────────────────────────────────

    def reset(self) -> dict[str, Any]:
        """Return to initial condition.  Clears history and tokens."""
        self.state = self.engine.initial_stocks()
        self.token_set = TokenSet(self.geometry)
        self.cf = ClimateFuture(mode=self.climate_mode, seed=self.seed)
        self.history = []
        self.paused = True
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "year": self.state.year,
            "paused": self.paused,
            "clock_rate": self.clock_rate,
            "climate_future": self.climate_mode,
            "seed": self.seed,
            "tokens": self.token_set.summary(),
            "ticks": len(self.history),
        }
