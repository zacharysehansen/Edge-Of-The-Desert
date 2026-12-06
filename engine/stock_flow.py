"""Stock-and-flow state model — PHASE4.md §4.2 Course A.

Layer 2 becomes a real state model: aquifer storage, Mead pool, population,
paved acres, and irrigated acres as stocks; controls set flows.  The engine
steps annually; Layer 1 evaluates once per simulated year for that year's
climate, never iterated month-to-month.  The measured ``reversion_per_month``
rates supply the physical damping.  The aquifer respects A.A.C.
R12-15-716(B)(2): 1,000 ft below land surface in the Tucson AMA.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from engine.climate import ClimateFuture, mead_bau
from engine.contract import output_record
from engine.models import MODEL_IDS
from engine.simulate import Engine

ROOT = Path(__file__).resolve().parents[1]
PROJECTIONS_DIR = ROOT / "data" / "processed" / "projections"

STRUCTURAL_OUTPUTS = ("groundwater", "grace", "ndvi", "surface_water", "wildlife")
START_YEAR = 2025

DEFAULT_ENSEMBLE_N = 20
ENSEMBLE_LO = 10   # percentile
ENSEMBLE_HI = 90


def _load_population_bau() -> dict[int, float]:
    """Load OEO medium-series Pima County population, keyed by year."""
    path = PROJECTIONS_DIR / "pima_population_oeo.csv"
    if not path.exists():
        return {}
    bau: dict[int, float] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            bau[int(row["year"])] = float(row["medium"])
    return bau


@dataclass
class Stocks:
    """Mutable annual state for the stock-and-flow model.

    Slider-equivalent stocks are tracked as *deltas from the Layer 2
    baselines* (the same units the existing sliders use), so they feed
    directly into ``lever_contribution`` without re-scaling.  Accumulated
    structural anomalies are separated into *rate* (damped integral) and
    *level* (recomputed each year from current stocks).
    """

    year: int = START_YEAR

    # Slider-equivalent deltas (same units as current sliders)
    population: float = 0.0       # extra people vs regional baseline (offset)
    irrigation: float = 0.0       # % change in irrigation (scale)
    mead: float = 0.0             # ft change in Mead elevation (offset)
    impervious: float = 0.0       # pp change in impervious (offset)

    # Accumulated rate-driven anomaly per model output (damped)
    rate_acc: dict[str, float] = field(
        default_factory=lambda: {k: 0.0 for k in MODEL_IDS}
    )

    def copy(self) -> Stocks:
        s = copy.copy(self)
        s.rate_acc = dict(s.rate_acc)
        return s


class StockFlowEngine:
    """Annual-stepping stock-and-flow engine (PHASE4.md §4.2 spine).

    Wraps the existing :class:`Engine` for Layer 1 (ONNX) and Layer 2
    (structural arithmetic), adding explicit annual state evolution with
    exponential damping from the measured ``reversion_per_month`` rates.
    """

    STATUTORY_DEPTH_LIMIT_FT = 1000.0

    def __init__(self, tier: str = "local"):
        self.tier = tier
        self.inner = Engine(tier=tier)
        self.structural = self.inner.structural
        self.reversion = self.structural.reversion
        self.params = self.structural.params
        self.seed = dict(self.inner.seed)
        self.output_stats = self.inner.output_stats

        # Groundwater stock-unit conversion constants
        gw_stock = self.output_stats["groundwater"].get("stock", {})
        self.gw_ref_depth = gw_stock.get("stock_reference", 0.0)
        self.gw_scale = gw_stock.get("stock_scale", 1.0)
        self.storage_af_per_ft = self.structural.c.get(
            "storage_af_per_ft", 707463
        )

        # Population BAU (OEO medium series for Pima County)
        self.pop_bau = _load_population_bau()
        self._pop_bau_max_year = max(self.pop_bau) if self.pop_bau else START_YEAR

        # Pre-compute annual decay factors: (1 − λ)^12
        self.annual_decay: dict[str, float] = {}
        for key, lam in self.reversion.items():
            self.annual_decay[key] = (1 - lam) ** 12 if lam > 0 else 1.0

        # Equilibrium emulator (lazy-loaded)
        self._emulator = None
        self._emulator_baseline: dict[str, float] | None = None

    # ── initialisation ──────────────────────────────────────────────────────

    def initial_stocks(self) -> Stocks:
        """All slider deltas start at zero — the regional baseline state."""
        return Stocks(year=START_YEAR)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _population_bau_growth(self, year: int) -> float:
        """Annual BAU population growth from OEO medium series.

        Beyond the OEO horizon (2060), growth is zero (population held flat).
        """
        if not self.pop_bau:
            return 0.0
        current = self.pop_bau.get(year)
        nxt = self.pop_bau.get(year + 1)
        if current is not None and nxt is not None:
            return nxt - current
        return 0.0

    def _climate_forcing(self, controls: dict) -> dict[str, float]:
        """Compute equilibrium climate forcing from emulator.

        Returns the delta from the baseline climate equilibrium for each
        model output.  At zero climate controls this is identically zero.
        """
        temp = controls.get("temperature_2m_c", 0.0)
        precip = controls.get("precipitation_mm_day", 0.0)
        pdsi = controls.get("nclimdiv_pdsi", 0.0)

        if temp == 0 and precip == 0 and pdsi == 0:
            return {k: 0.0 for k in MODEL_IDS}

        if self._emulator is None:
            from engine.equilibrium import EquilibriumEmulator
            self._emulator = EquilibriumEmulator()
            self._emulator_baseline = self._emulator.predict(0, 0, 0)

        current = self._emulator.predict(temp, precip, pdsi)
        baseline = self._emulator_baseline
        return {k: current[k] - baseline[k] for k in MODEL_IDS}

    def _stocks_to_deltas(self, state: Stocks) -> dict[str, float]:
        """Convert stock values to the slider-delta dict Layer 2 expects."""
        return {
            "population": state.population,
            "irrigation_total_withdrawal_mgd": state.irrigation,
            "mead_pool_elevation": state.mead,
            "impervious_pct": state.impervious,
        }

    # ── annual step ─────────────────────────────────────────────────────────

    def step(
        self,
        state: Stocks,
        controls: dict[str, float] | None = None,
        month: int = 7,
    ) -> tuple[Stocks, dict[str, dict]]:
        """Advance one year.  Returns ``(next_state, output_records)``.

        Parameters
        ----------
        state : Stocks
            Current annual state.
        controls : dict
            User controls (rates of change per year):
            - ``population_rate``: extra people per year above BAU
            - ``irrigation_rate_pct_yr``: annual pp added to irrigation delta
            - ``impervious_rate_pp_yr``: annual pp added to impervious delta
            - ``mead_pool_elevation``: fixed offset from Mead baseline (ft)
            - ``public_supply_groundwater_mgd``: fixed % delta (optional)
            - ``temperature_2m_c``: climate temperature offset (°C)
            - ``precipitation_mm_day``: climate precipitation offset (%)
            - ``nclimdiv_pdsi``: climate drought index offset
        month : int
            Representative month for climate evaluation (default July).
        """
        controls = controls or {}
        ns = state.copy()
        ns.year = state.year + 1

        # ── 0. Climate forcing from equilibrium emulator ───────────────────
        climate = self._climate_forcing(controls)

        # ── 1. Evolve human stocks ──────────────────────────────────────────

        # Population: BAU growth + user deviation rate
        bau_growth = self._population_bau_growth(state.year)
        ns.population = state.population + bau_growth + controls.get(
            "population_rate", 0.0
        )

        # Irrigation: additive annual change (pp of baseline %)
        ns.irrigation = state.irrigation + controls.get(
            "irrigation_rate_pct_yr", 0.0
        )

        # Impervious: derived from token set when active, else rate control
        if "_token_impervious_pp" in controls:
            ns.impervious = controls["_token_impervious_pp"]
        else:
            ns.impervious = state.impervious + controls.get(
                "impervious_rate_pp_yr", 0.0
            )

        # Mead: fixed offset from baseline (BAU trajectory in ticket 15)
        ns.mead = controls.get("mead_pool_elevation", 0.0)

        # ── 2. Slider deltas from current stocks ───────────────────────────

        deltas = self._stocks_to_deltas(ns)
        # Token overlays (additive; used by Session for dynamic tokens)
        if "_token_population" in controls:
            deltas["population"] += controls["_token_population"]
        if "_token_irrigation" in controls:
            deltas["irrigation_total_withdrawal_mgd"] += controls[
                "_token_irrigation"
            ]
        # Optional fixed slider overrides
        for k in ("public_supply_groundwater_mgd",):
            if k in controls:
                deltas[k] = controls[k]

        # ── 3. Separate rate and level structural contributions ─────────────

        rates: dict[str, float] = {out: 0.0 for out in STRUCTURAL_OUTPUTS}
        levels: dict[str, float] = {out: 0.0 for out in STRUCTURAL_OUTPUTS}

        for lever in self.params["levers"]:
            c = self.structural.lever_contribution(lever, deltas)
            if c == 0:
                continue
            if lever["kind"] == "rate":
                rates[lever["output"]] += c
            else:
                levels[lever["output"]] += c

        # Direct streamflow from riparian restoration tokens
        flow_cfs = controls.get("_flow_cfs_direct", 0.0)
        if flow_cfs:
            levels["surface_water"] += self.structural.flow_to_log_anomaly(
                flow_cfs
            )

        # ── 4. Step rate accumulations with annual damping ──────────────────

        for key in MODEL_IDS:
            lam = self.reversion.get(key, 0.0)
            rate = rates.get(key, 0.0)
            prev = state.rate_acc.get(key, 0.0)

            if lam > 0:
                decay = self.annual_decay[key]
                ns.rate_acc[key] = prev * decay + (rate / lam) * (1 - decay)
            elif rate != 0:
                ns.rate_acc[key] = prev + rate * 12

        # ── 5. Assemble output anomalies ────────────────────────────────────

        # anomaly = seed + climate_delta + rate_acc + level
        displacements: dict[str, float] = {}
        anomalies: dict[str, float] = {}
        for key in MODEL_IDS:
            d = ns.rate_acc[key] + levels.get(key, 0.0)
            displacements[key] = d
            anomalies[key] = self.seed[key] + climate.get(key, 0.0) + d

        # ── 6. Transfers (surface_water → wildlife) ─────────────────────────

        for transfer in self.params["transfers"]:
            src_disp = displacements.get(transfer["from"], 0.0)
            if src_disp != 0:
                anomalies[transfer["to"]] += (
                    self.structural.c[transfer["constant"]] * src_disp
                )

        # ── 7. Aquifer bound — 1,000 ft statutory limit ────────────────────

        gw_anom = anomalies["groundwater"]
        gw_depth = self.gw_ref_depth + gw_anom * self.gw_scale
        clamped = False
        if gw_depth > self.STATUTORY_DEPTH_LIMIT_FT:
            clamped_anom = (
                self.STATUTORY_DEPTH_LIMIT_FT - self.gw_ref_depth
            ) / self.gw_scale
            ns.rate_acc["groundwater"] -= gw_anom - clamped_anom
            anomalies["groundwater"] = clamped_anom
            gw_depth = self.STATUTORY_DEPTH_LIMIT_FT
            clamped = True

        # ── 8. Build §8 output records ──────────────────────────────────────

        outputs: dict[str, dict] = {}
        years_elapsed = ns.year - START_YEAR
        for key in MODEL_IDS:
            sv = self.inner._to_stock(key, anomalies[key])
            os_ = self.output_stats[key]
            st = os_.get("stock", {})

            outputs[key] = output_record(
                key,
                sv,
                display_min=st.get("stock_display_min", os_["min"]),
                display_max=st.get("stock_display_max", os_["max"]),
                years_elapsed=years_elapsed,
            )
            outputs[key]["anomaly"] = anomalies[key]
            outputs[key]["year"] = ns.year
            if key == "groundwater":
                outputs[key]["clamped"] = clamped

        return ns, outputs

    # ── trajectory ──────────────────────────────────────────────────────────

    def _run_trajectory(
        self,
        controls: dict[str, float],
        horizon_years: int,
        month: int,
        climate_future: ClimateFuture,
        mead_bau_traj: dict[int, float],
        token_deltas: dict[str, float] | None = None,
        schedule: Callable[[int], dict[str, float]] | None = None,
    ) -> list[dict[str, Any]]:
        """Run a single trajectory with year-dependent climate and BAU Mead.

        *schedule*, if given, is called with the 1-based year index and returns
        that year's control overlays (``_token_population``,
        ``_token_impervious_pp``, ``_token_irrigation``,
        ``public_supply_groundwater_mgd``).  An empty overlay changes nothing.
        """
        state = self.initial_stocks()

        if token_deltas:
            state.population += token_deltas.get("population", 0.0)
            state.irrigation += token_deltas.get(
                "irrigation_total_withdrawal_mgd", 0.0
            )

        trajectory: list[dict] = []

        for _ in range(horizon_years):
            year = state.year + 1

            year_controls = dict(controls)

            if token_deltas:
                year_controls["_token_impervious_pp"] = token_deltas.get(
                    "impervious_pct", 0.0
                )
                flow_cfs = token_deltas.get("_flow_cfs", 0.0)
                if flow_cfs:
                    year_controls["_flow_cfs_direct"] = flow_cfs

            if schedule is not None:
                year_controls.update(schedule(year - START_YEAR))

            # Year-dependent climate forcing from the climate future
            t, p, d = climate_future.forcing(year)
            year_controls["temperature_2m_c"] = (
                t + controls.get("temperature_2m_c", 0.0)
            )
            year_controls["precipitation_mm_day"] = (
                p + controls.get("precipitation_mm_day", 0.0)
            )
            year_controls["nclimdiv_pdsi"] = (
                d + controls.get("nclimdiv_pdsi", 0.0)
            )

            # BAU Mead trajectory (user offset is additive)
            bau_mead = mead_bau_traj.get(year, 0.0)
            year_controls["mead_pool_elevation"] = (
                bau_mead + controls.get("mead_pool_elevation", 0.0)
            )

            state, outputs = self.step(state, year_controls, month)

            gw = outputs["groundwater"]["value"]
            outputs["_stocks"] = {
                "year": state.year,
                "population_delta": state.population,
                "irrigation_delta_pct": state.irrigation,
                "mead_delta_ft": state.mead,
                "impervious_delta_pp": state.impervious,
                "aquifer_depth_ft": gw,
                "aquifer_storage_af": (
                    (self.STATUTORY_DEPTH_LIMIT_FT - gw)
                    * self.storage_af_per_ft
                ),
            }
            trajectory.append(outputs)

        return trajectory

    def _compute_ensemble(
        self,
        controls: dict[str, float],
        horizon_years: int,
        month: int,
        mode: str,
        base_seed: int,
        n: int,
        mead_bau_traj: dict[int, float],
        token_deltas: dict[str, float] | None = None,
        schedule: Callable[[int], dict[str, float]] | None = None,
    ) -> list[dict[str, dict[str, float]]]:
        """Run *n* climate seeds; return per-year 10th/90th percentile."""
        model_list = list(MODEL_IDS)
        values = [
            {k: [] for k in model_list} for _ in range(horizon_years)
        ]

        for i in range(n):
            cf = ClimateFuture(mode=mode, seed=base_seed + i + 1)
            traj = self._run_trajectory(
                controls, horizon_years, month, cf, mead_bau_traj,
                token_deltas, schedule,
            )
            for yr_idx, outputs in enumerate(traj):
                for key in model_list:
                    values[yr_idx][key].append(outputs[key]["value"])

        bands: list[dict[str, dict[str, float]]] = []
        for yr_idx in range(horizon_years):
            yr_band: dict[str, dict[str, float]] = {}
            for key in model_list:
                arr = np.array(values[yr_idx][key])
                yr_band[key] = {
                    "p10": float(np.percentile(arr, ENSEMBLE_LO)),
                    "p90": float(np.percentile(arr, ENSEMBLE_HI)),
                }
            bands.append(yr_band)
        return bands

    def simulate(
        self,
        controls: dict[str, float] | None = None,
        horizon_years: int = 100,
        month: int = 7,
        climate_future: str = "hold",
        seed: int = 42,
        ensemble_n: int = 0,
        token_set: Any | None = None,
        schedule: Callable[[int], dict[str, float]] | None = None,
    ) -> list[dict[str, Any]]:
        """Run a full trajectory.  Returns one output dict per year.

        Each entry has the §8 output records for all six models plus a
        ``_stocks`` sub-dict with the human stock values and derived
        aquifer storage at that year.

        Parameters
        ----------
        climate_future : str
            One of ``"hold"``, ``"observed_trend"``, ``"hot_dry"``.
        seed : int
            RNG seed for stochastic climate variability.
        ensemble_n : int
            If > 0, compute a climate-variability ensemble over *n*
            additional seeds and populate ``band_low`` / ``band_high``.
        token_set : TokenSet, optional
            Placed tokens; converts to slider deltas via :meth:`to_slider_deltas`.
        schedule : callable, optional
            Year-by-year control overlays (see :meth:`_run_trajectory`); applied
            to the scenario and ensemble runs, never to the BAU reference.
        """
        controls = dict(controls or {})
        mead_traj = mead_bau()
        tok = token_set.to_slider_deltas() if token_set else None

        cf = ClimateFuture(mode=climate_future, seed=seed)

        # BAU reference: same climate, no user interventions, no tokens
        bau_traj = self._run_trajectory(
            controls={}, horizon_years=horizon_years,
            month=month, climate_future=cf, mead_bau_traj=mead_traj,
        )

        # Scenario trajectory (with user controls + tokens)
        scenario_traj = self._run_trajectory(
            controls=controls, horizon_years=horizon_years,
            month=month, climate_future=cf, mead_bau_traj=mead_traj,
            token_deltas=tok, schedule=schedule,
        )

        # Merge bau_value into scenario outputs
        for i, outputs in enumerate(scenario_traj):
            bau = bau_traj[i]
            for key in MODEL_IDS:
                outputs[key]["bau_value"] = bau[key]["value"]

        # Ensemble band (optional)
        if ensemble_n > 0:
            bands = self._compute_ensemble(
                controls, horizon_years, month,
                climate_future, seed, ensemble_n, mead_traj, tok, schedule,
            )
            for i, outputs in enumerate(scenario_traj):
                for key in MODEL_IDS:
                    outputs[key]["band_low"] = bands[i][key]["p10"]
                    outputs[key]["band_high"] = bands[i][key]["p90"]

        return scenario_traj
