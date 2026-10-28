# 18 — Fire-ignition measurement

**What to build:** A research script that measures the relationship between human ignition density and distance-to-development using `data/raw/wildfire/` (fire perimeters 1984–2023) and `data/raw/NLCD/` (annual impervious cover 1995–2024). Uses the project's standing three-part decision rule (Δ > 0, 4 of 5 folds, |t| ≥ 2), declared before the run. If the result is REAL: a human→wildfire coefficient ships with source and status tags. If NULL: wildfire is labelled climate-only and the null is recorded in PHASE3_PLAN.md alongside the other experiment nulls. Expects a possible sign tension: development adds ignitions (sprawl edge) but removes fuel (dense core). Writes `model/experiment_fire_ignition.json`.

**Blocked by:** None — can start immediately (independent research pass).

**Status:** done

- [x] Ignition points are extracted from the fire perimeter dataset
- [x] Distance-to-development is computed from NLCD impervious surface for each ignition
- [x] The relationship is tested under the three-part rule: Δ > 0, 4/5 folds, |t| ≥ 2
- [x] If REAL: coefficient, confidence interval, and source are written to the experiment JSON
- [x] If NULL: the null is recorded and wildfire is flagged as climate-only
- [x] Sign tension between core (fuel removal) and edge (ignition) is investigated and reported
- [x] Decision rule is declared in the script's docstring before the measurement code

**Implementation notes (2026-09-23):**
- `scripts/phase4/fire_ignition_measurement.py`: research script with declared decision rule
- Data: 841 AZ wildfires (MTBS FOD points, 1995–2025) × NLCD fractional impervious 2023
- Method: logistic regression on log(distance-to-nearest-developed-pixel) with random negatives
- Distance computed via windowed NLCD reads around each ignition point (200-pixel search radius)
- **RESULT: REAL** — all three criteria pass decisively:
  1. Δ > 0: YES (coef = −0.5855; negative = closer to development = more fires)
  2. 4/5 folds: YES (5/5 folds same sign)
  3. |t| ≥ 2: YES (|t| = 13.11)
- Welch t-test independently confirms: t = −21.97, p = 5×10⁻⁹⁵
- Sign tension resolved: ignition proximity dominates across ALL distance bands
  - Near (<1 km): 103.1 fires/km²
  - Mid (1–3 km): 15.3 fires/km²
  - Far (>3 km): 1.6 fires/km²
  - No non-monotone reversal — the dense-core fuel-removal effect doesn't overcome WUI ignition
- Output: `model/experiment_fire_ignition.json` with coefficient, decision rule results, and sign tension analysis
- Coefficient ships as MEASURED with MTBS × NLCD source tag
