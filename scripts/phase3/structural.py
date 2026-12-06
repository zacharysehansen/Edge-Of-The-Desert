"""Python mirror of frontend/structural.js — Layer 2 and Layer 3 arithmetic.

Both implementations read the same `frontend/structural_params.json`, so what is
duplicated here is roughly forty lines of formula and never a number.
`scripts/phase3/check_catalog_parity.py` compares the two on a fixed scenario set, so
the headless acceptance sweep cannot drift away from what the browser computes.

See frontend/structural.js for the reasoning; this file deliberately carries no
argument of its own, only the same operations in the same order.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "frontend" / "structural_params.json"
LOCAL_PARAMS_PATH = ROOT / "frontend" / "local_structural_params.json"

CUBIC_M_PER_AF = 1233.48

STRUCTURAL_OUTPUTS = ("groundwater", "grace", "ndvi", "surface_water", "wildlife")

CONSTANT_RENAMES = {
    "local_baseline_cfs": "regional_baseline_cfs",
    "pima_municipal_share": "cochise_municipal_to_irrigation_share",
}

SKIP_LOCAL_KEYS = {"well_depth_stats", "statutory_depth_limit_ft"}


def build_local_params() -> dict:
    """Merge regional params with local constant overrides for the Tucson-basin tier."""
    regional = json.loads(PARAMS_PATH.read_text())
    local = json.loads(LOCAL_PARAMS_PATH.read_text())

    merged = json.loads(json.dumps(regional))
    for key, entry in local["constants"].items():
        if key in SKIP_LOCAL_KEYS:
            continue
        target_key = CONSTANT_RENAMES.get(key, key)
        if target_key in merged["constants"]:
            merged["constants"][target_key] = entry

    share = local["pumping_shares"]["irrigation_total_withdrawal_mgd"]
    merged["constants"]["irrigation_withdrawal_share"] = {
        "value": share["value"],
        "status": share["status"],
        "source": "local_structural_params.json pumping_shares: the local domain's share "
                  "of regional irrigation withdrawal. Rescales the irrigated-greenness lever "
                  "to the local withdrawal.",
    }
    return merged

# Below this, two evaluations of the same formula differ only by floating-point
# noise, not by a parameter band. Used to decide whether a constant is "relevant".
BAND_EPS = 1e-12

SQ_M_PER_ACRE = 4046.8564224
CFS_PER_CMS = 35.3147


class Structural:
    def __init__(self, params: dict | None = None):
        self.params = params or json.loads(PARAMS_PATH.read_text())
        self.c = {k: v["value"] for k, v in self.params["constants"].items()}
        self.reversion = {
            k: v["value"] for k, v in self.params["reversion_per_month"].items()
        }
        self.pumping_per_unit = {
            k: v["value"] for k, v in self.params["pumping_mgd_per_slider_unit"].items()
        }

    # ── the pumping chain ────────────────────────────────────────────────────

    def pumping_af_per_month(self, slider: str, delta: float) -> float:
        per_unit = self.pumping_per_unit.get(slider)
        if per_unit is None:
            return 0.0
        return per_unit * delta * self.c["af_per_mgd_month"]

    def mead_reduction_kaf_per_year(self, elevation_ft: float) -> float:
        for tier in self.params["mead_tiers"]:
            if elevation_ft > tier["above"]:
                return float(tier["az_combined_kaf"])
        return float(self.params["mead_tiers"][-1]["az_combined_kaf"])

    def mead_substituted_pumping_af_per_month(self, delta: float) -> float:
        baseline = self.params["mead_baseline_elevation"]
        cut_kaf = self.mead_reduction_kaf_per_year(
            baseline + delta
        ) - self.mead_reduction_kaf_per_year(baseline)
        return (
            cut_kaf
            * 1000.0
            * self.c["region_share_of_az_reduction"]
            * self.c["groundwater_substitution_fraction"]
        ) / 12.0

    def flow_to_log_anomaly(self, delta_cfs: float) -> float:
        return math.log(max(1e-6, 1 + delta_cfs / self.c["regional_baseline_cfs"]))

    def runoff_cfs(self, delta_impervious_points: float) -> float:
        contrast = (
            self.c["runoff_coefficient_impervious"]
            - self.c["runoff_coefficient_natural"]
        )
        region_m2 = self.c["region_acres"] * SQ_M_PER_ACRE
        depth_m_per_s = self.c["mean_precipitation_mm_day"] / 1000 / 86400
        return (
            (delta_impervious_points / 100) * contrast * depth_m_per_s * region_m2
            * CFS_PER_CMS
        )

    # ── per-lever forcing ────────────────────────────────────────────────────

    def lever_contribution(self, lever: dict, deltas: dict) -> float:
        delta = deltas.get(lever["slider"], 0.0)
        if delta == 0:
            return 0.0
        scale = self.c[lever["scale"]] if lever.get("scale") else 1.0
        return scale * self._path_contribution(lever, delta)

    def _path_contribution(self, lever: dict, delta: float) -> float:
        path = lever["path"]

        if path == "pumping_to_depth":
            return (
                self.pumping_af_per_month(lever["slider"], delta)
                / self.c["storage_af_per_ft"]
            )
        if path == "mead_tier_to_depth":
            return (
                self.mead_substituted_pumping_af_per_month(delta)
                / self.c["storage_af_per_ft"]
            )
        if path == "pumping_to_storage":
            return (
                -self.pumping_af_per_month(lever["slider"], delta)
                * self.c["grace_units_per_af"]
            )
        if path == "mead_tier_to_storage":
            return (
                -self.mead_substituted_pumping_af_per_month(delta)
                * self.c["grace_units_per_af"]
            )
        if path == "effluent_to_flow":
            mgd = (
                delta
                * (self.c["gpcd_groundwater"] / 1e6)
                * self.c["effluent_return_fraction"]
            )
            return self.flow_to_log_anomaly(mgd * self.c["cfs_per_mgd"])
        if path == "runoff_to_flow":
            return self.flow_to_log_anomaly(self.runoff_cfs(delta))
        if path == "capture_to_flow":
            captured = (
                self.pumping_af_per_month(lever["slider"], delta)
                * self.c["stream_capture_fraction"]
            )
            return self.flow_to_log_anomaly(-captured * self.c["cfs_per_af_month"])
        if path == "mead_capture_to_flow":
            captured = (
                self.mead_substituted_pumping_af_per_month(delta)
                * self.c["stream_capture_fraction"]
            )
            return self.flow_to_log_anomaly(-captured * self.c["cfs_per_af_month"])
        if path == "landcover_impervious":
            return (delta / 100.0) * (self.c["ndvi_impervious"] - self.c["ndvi_natural"])
        if path == "landcover_irrigated":
            # The slider is a share of the REGIONAL withdrawal; the irrigated
            # fraction belongs to the tier's own area.  On the local tier the
            # change is rescaled to a share of the local withdrawal (fixed
            # 2026-11-24: it read 4.2% of its true size).  1.0 regionally.
            share = self.c.get("irrigation_withdrawal_share", 1.0)
            return (
                (delta / 100.0 / share)
                * self.c["irrigated_fraction"]
                * (self.c["ndvi_irrigated_crop"] - self.c["ndvi_natural"])
            )
        raise ValueError(f"Unknown structural path '{path}'")

    # ── Layer 3 ──────────────────────────────────────────────────────────────

    @staticmethod
    def integrate_rate(per_month: float, lam: float, months: int) -> float:
        if months <= 0:
            return 0.0
        if lam <= 0:
            raise ValueError(
                "Refusing to integrate without a reversion rate: naive accumulation "
                "is unbounded (PHASE3_PLAN.md §4a)."
            )
        return (per_month / lam) * (1 - (1 - lam) ** months)

    def integrate_learned_residual(
        self, output: str, residual: float, months: int
    ) -> float:
        if not self.params["integrate_learned_residual"]["value"]:
            return residual
        lam = self.reversion.get(output, 0.0)
        if lam <= 0:
            return residual
        return self.integrate_rate(residual, lam, months)

    # ── parameter bands ──────────────────────────────────────────────────────
    #
    # Every Layer 2 number the UI renders is a product of constants, and twelve of
    # those constants ship with a declared `band`. Ten of the twelve still feed a lever
    # path: six UNTESTED, and since
    # PHASE3_PLAN.md §12a the dominant one (`storage_af_per_ft`, 184,023..289,336)
    # MEASURED but with t = +1.78 at the horizon it is used. A card showing only the
    # point estimate is claiming a precision the parameters do not have, which is the
    # same failure mode in miniature as the one this whole layer exists to fix.
    #
    # The other two — `specific_yield` and `alluvial_fraction` — went vestigial in §12a:
    # `storage_af_per_ft` used to be their product with the region area and is now
    # measured directly, so they survive only as inputs to structural_params.py's
    # comparison note. `response_band` finds them irrelevant to every scenario rather
    # than being told to skip them, which is the property that makes the perturbation
    # scan worth having over a hardcoded map.
    #
    # The range is computed by evaluating the corners of the relevant bands rather
    # than by propagating derivatives: every path here is a product, quotient or
    # difference of positive quantities composed with a log, so each is monotone in
    # each constant across its band, and the corner extremes ARE the extremes. It is
    # also the only version that stays correct when two levers share a constant —
    # all three pumping levers divide by `storage_af_per_ft`, so they move together
    # and summing independent per-lever minima would understate the width.
    #
    # "Relevant" is detected by perturbation, not from a hardcoded path -> constant
    # map, for the same reason `climateOnly()` derives its keys from `panel` instead
    # of listing them: a map would drift the first time a path gained a factor.

    def banded_constants(self) -> list[str]:
        return [
            name
            for name, spec in self.params["constants"].items()
            if isinstance(spec, dict) and spec.get("band")
        ]

    def _eval_with(
        self, overrides: dict, deltas: dict, month: int, duration_months: int
    ) -> dict:
        saved = {k: self.c[k] for k in overrides}
        self.c.update(overrides)
        try:
            return self.response(deltas, month, duration_months)
        finally:
            self.c.update(saved)

    def response_band(self, deltas: dict, month: int, duration_months: int) -> dict:
        """Low/high envelope of every total and lever displacement over the bands.

        Returns the same shape as `response`, with `total` replaced by `[lo, hi]` and
        each lever carrying `displacementBand` plus `drivers` — the banded constants
        that actually move it, so the interface can say *why* the range is wide.
        """
        base = self.response(deltas, month, duration_months)
        candidates = self.banded_constants()

        relevant = []
        for name in candidates:
            probe = self._probe_value(name)
            alt = self._eval_with({name: probe}, deltas, month, duration_months)
            if any(
                abs(alt[out]["total"] - base[out]["total"]) > BAND_EPS
                for out in STRUCTURAL_OUTPUTS
            ):
                relevant.append(name)

        bands = {
            out: {
                "total": [base[out]["total"], base[out]["total"]],
                "byLever": {
                    lever_id: {
                        "displacementBand": [entry["displacement"]] * 2,
                        "drivers": [],
                    }
                    for lever_id, entry in base[out]["byLever"].items()
                },
            }
            for out in STRUCTURAL_OUTPUTS
        }

        for corner in itertools.product(
            *[self.params["constants"][n]["band"] for n in relevant]
        ):
            trial = self._eval_with(
                dict(zip(relevant, corner, strict=True)), deltas, month, duration_months
            )
            for out in STRUCTURAL_OUTPUTS:
                span = bands[out]["total"]
                span[0] = min(span[0], trial[out]["total"])
                span[1] = max(span[1], trial[out]["total"])
                for lever_id, entry in trial[out]["byLever"].items():
                    target = bands[out]["byLever"].get(lever_id)
                    if target is None:
                        continue
                    pair = target["displacementBand"]
                    pair[0] = min(pair[0], entry["displacement"])
                    pair[1] = max(pair[1], entry["displacement"])

        self._attribute_drivers(bands, base, relevant, deltas, month, duration_months)
        return {"outputs": bands, "relevant_constants": relevant}

    def _probe_value(self, name: str) -> float:
        """The band end that differs from the shipped value, so a probe moves."""
        lo, hi = self.params["constants"][name]["band"]
        return hi if hi != self.c[name] else lo

    def _attribute_drivers(  # noqa: PLR0913
        self,
        bands: dict,
        base: dict,
        relevant: list[str],
        deltas: dict,
        month: int,
        duration_months: int,
    ) -> None:
        """Record which banded constants move each lever, so a card can say why.

        Separate from the envelope because it answers a different question: the
        envelope needs the joint corners, this needs one constant at a time.
        """
        for name in relevant:
            alt = self._eval_with(
                {name: self._probe_value(name)}, deltas, month, duration_months
            )
            for out in STRUCTURAL_OUTPUTS:
                for lever_id, entry in base[out]["byLever"].items():
                    moved = alt[out]["byLever"].get(lever_id, {}).get("displacement")
                    if moved is None:
                        continue
                    if abs(moved - entry["displacement"]) > BAND_EPS:
                        bands[out]["byLever"][lever_id]["drivers"].append(name)

    # ── public entry point ───────────────────────────────────────────────────

    def response(self, deltas: dict, month: int, duration_months: int) -> dict:
        result = {out: {"total": 0.0, "byLever": {}} for out in STRUCTURAL_OUTPUTS}
        for lever in self.params["levers"]:
            contribution = self.lever_contribution(lever, deltas)
            if contribution == 0:
                continue
            displacement = (
                self.integrate_rate(
                    contribution, self.reversion.get(lever["output"], 0.0), duration_months
                )
                if lever["kind"] == "rate"
                else contribution
            )
            bucket = result[lever["output"]]
            bucket["total"] += displacement
            bucket["byLever"][lever["id"]] = {
                "displacement": displacement,
                "perMonth": contribution if lever["kind"] == "rate" else None,
                "kind": lever["kind"],
                "tier": lever["tier"],
                "slider": lever["slider"],
            }

        for transfer in self.params["transfers"]:
            source = result.get(transfer["from"])
            if not source or source["total"] == 0:
                continue
            displacement = self.c[transfer["constant"]] * source["total"]
            bucket = result[transfer["to"]]
            bucket["total"] += displacement
            bucket["byLever"][transfer["id"]] = {
                "displacement": displacement,
                "perMonth": None,
                "kind": "transfer",
                "tier": transfer["tier"],
                "from": transfer["from"],
            }
        return result

    def pumping_af_per_month_all(self, deltas: dict) -> dict[str, float]:
        """Total pumping AF/month per slider, including Mead substitution."""
        result = {}
        for slider in deltas:
            delta = deltas[slider]
            if delta == 0:
                continue
            af = self.pumping_af_per_month(slider, delta)
            if af != 0:
                result[slider] = af
        mead_delta = deltas.get("mead_pool_elevation", 0)
        if mead_delta != 0:
            result["mead_pool_elevation"] = self.mead_substituted_pumping_af_per_month(
                mead_delta
            )
        return result


# ── Nested budget (PHASE4.md §3 D2b) ────────────────────────────────────────


def build_rest_of_region_params() -> dict:
    """Derive rest-of-region constants by subtracting local from regional.

    Extensive quantities (acres, irrigated acres, storage, streamflow baseline)
    are subtracted; intensive quantities (coefficients, fractions) are kept at
    the regional value — they describe the physics, not the footprint.
    """
    regional = json.loads(PARAMS_PATH.read_text())
    local = json.loads(LOCAL_PARAMS_PATH.read_text())
    rc = regional["constants"]
    lc = local["constants"]

    rest = json.loads(json.dumps(regional))

    rest_acres = rc["region_acres"]["value"] - lc["region_acres"]["value"]
    rest["constants"]["region_acres"]["value"] = rest_acres
    rest["constants"]["irrigated_acres"]["value"] = (
        rc["irrigated_acres"]["value"] - lc["irrigated_acres"]["value"]
    )
    rest["constants"]["irrigated_fraction"]["value"] = (
        rest["constants"]["irrigated_acres"]["value"] / rest_acres
    )
    rest_area_m2 = rest_acres * SQ_M_PER_ACRE
    rest["constants"]["grace_units_per_af"]["value"] = CUBIC_M_PER_AF / rest_area_m2
    rest["constants"]["regional_baseline_cfs"]["value"] = (
        rc["regional_baseline_cfs"]["value"]
        - lc.get("local_baseline_cfs", lc.get("regional_baseline_cfs", {})).get(
            "value", 0
        )
    )
    area_fraction = rest_acres / rc["region_acres"]["value"]
    rest["constants"]["storage_af_per_ft"]["value"] = (
        rc["storage_af_per_ft"]["value"] * area_fraction
    )

    return rest


class NestedBudget:
    """Computes regional Layer 2 as local + rest-of-region (PHASE4.md §3 D2b).

    The pumping shares come from local_structural_params.json and define what
    fraction of each slider's effect lands inside the local domain.  The
    conservation identity — total AF = local AF + rest AF — holds by
    construction and is verified by ``slider_sensitivity.py --mode
    no-double-count-nested``.
    """

    def __init__(
        self,
        regional_params: dict | None = None,
        local_params: dict | None = None,
        rest_params: dict | None = None,
    ):
        regional_params = regional_params or json.loads(PARAMS_PATH.read_text())
        local_params = local_params or build_local_params()
        rest_params = rest_params or build_rest_of_region_params()

        self.regional = Structural(regional_params)
        self.local = Structural(local_params)
        self.rest = Structural(rest_params)

        raw_shares = json.loads(LOCAL_PARAMS_PATH.read_text()).get(
            "pumping_shares", {}
        )
        self.shares: dict[str, float] = {
            k: v["value"]
            for k, v in raw_shares.items()
            if isinstance(v, dict) and "value" in v
        }
        self.area_share = (
            local_params["constants"]["region_acres"]["value"]
            / regional_params["constants"]["region_acres"]["value"]
        )

    def share_for(self, slider: str) -> float:
        return self.shares.get(slider, self.area_share)

    def split_deltas(self, deltas: dict) -> tuple[dict, dict]:
        """Split regional deltas into local and rest-of-region portions."""
        local_d, rest_d = {}, {}
        for k, v in deltas.items():
            s = self.share_for(k)
            local_d[k] = v * s
            rest_d[k] = v * (1 - s)
        return local_d, rest_d

    def pumping_budget(
        self, deltas: dict, month: int, duration_months: int
    ) -> dict[str, dict[str, float]]:
        """AF/month breakdown by slider: regional, local, rest.

        The conservation identity total = local + rest is guaranteed because
        both are computed from the same regional total × share.
        """
        regional_af = self.regional.pumping_af_per_month_all(deltas)
        budget: dict[str, dict[str, float]] = {}
        for slider, af in regional_af.items():
            s = self.share_for(slider)
            budget[slider] = {
                "regional_af": af,
                "local_af": af * s,
                "rest_af": af * (1 - s),
            }
        return budget

    def response(
        self, deltas: dict, month: int, duration_months: int
    ) -> dict[str, dict]:
        """Regional response as local + rest-of-region.

        Each tier computes its own structural response from its share of the
        slider deltas and its own constants.  The regional total for each
        output is the sum of the two tiers — which for intensive quantities
        like depth is an area-weighted average expressed as a sum of
        area-proportional terms (because each tier's storage_af_per_ft is
        area-proportional to the regional value).
        """
        local_d, rest_d = self.split_deltas(deltas)
        local_resp = self.local.response(local_d, month, duration_months)
        rest_resp = self.rest.response(rest_d, month, duration_months)

        combined = {}
        for out in STRUCTURAL_OUTPUTS:
            combined[out] = {
                "total": local_resp[out]["total"] + rest_resp[out]["total"],
                "local": local_resp[out]["total"],
                "rest": rest_resp[out]["total"],
                "byLever": {},
            }
            all_ids = set(local_resp[out]["byLever"]) | set(
                rest_resp[out]["byLever"]
            )
            for lid in all_ids:
                l_entry = local_resp[out]["byLever"].get(lid, {})
                r_entry = rest_resp[out]["byLever"].get(lid, {})
                combined[out]["byLever"][lid] = {
                    "displacement": l_entry.get("displacement", 0)
                    + r_entry.get("displacement", 0),
                    "local": l_entry.get("displacement", 0),
                    "rest": r_entry.get("displacement", 0),
                }
        return combined
