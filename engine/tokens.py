"""Token vocabulary — PHASE4.md §7, LAND_USE_TOKENS.md.

Six land-use tokens, each converting to a set of slider deltas through
the existing Layer 2 structural arithmetic.  Geometry parameters
(``parcels_per_domain``, ``acres_per_token``) are carried as explicit
open parameters until the installation team answers them.

    from engine.tokens import TokenGeometry, TokenSet

    geo = TokenGeometry(domain_acres=2_254_643)
    ts = TokenSet(geo)
    ts.place("subdivision", parcel_id=17)
    ts.place("farm", parcel_id=42)
    deltas = ts.to_slider_deltas()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

AF_PER_MGD_YR = 1120.0


TOKEN_DEFS: dict[str, dict[str, Any]] = {
    "subdivision": {
        "opposite": "dense_infill",
        "people_per_developed_acre": 7.5,
        "developed_fraction": 0.50,
        "impervious_of_developed": 0.35,
        "irrigation_af_per_acre_yr": 0.0,
        "recharge_af_per_acre_yr": 0.0,
        "flow_cfs_per_developed_acre": 0.0,
    },
    "dense_infill": {
        "opposite": "subdivision",
        "people_per_developed_acre": 37.5,
        "developed_fraction": 0.10,
        "impervious_of_developed": 0.70,
        "irrigation_af_per_acre_yr": 0.0,
        "recharge_af_per_acre_yr": 0.0,
        "flow_cfs_per_developed_acre": 0.0,
    },
    "farm": {
        "opposite": "retire_farm",
        "people_per_developed_acre": 0.0,
        "developed_fraction": 0.80,
        "impervious_of_developed": 0.0,
        "irrigation_af_per_acre_yr": 3.5,
        "recharge_af_per_acre_yr": 0.0,
        "flow_cfs_per_developed_acre": 0.0,
    },
    "retire_farm": {
        "opposite": "farm",
        "people_per_developed_acre": 0.0,
        "developed_fraction": 0.80,
        "impervious_of_developed": 0.0,
        "irrigation_af_per_acre_yr": -3.5,
        "recharge_af_per_acre_yr": 0.0,
        "flow_cfs_per_developed_acre": 0.0,
    },
    "recharge_basin": {
        "opposite": None,
        "people_per_developed_acre": 0.0,
        "developed_fraction": 0.10,
        "impervious_of_developed": 0.0,
        "irrigation_af_per_acre_yr": 0.0,
        "recharge_af_per_acre_yr": 30.0,
        "flow_cfs_per_developed_acre": 0.0,
    },
    "riparian_restoration": {
        "opposite": None,
        "people_per_developed_acre": 0.0,
        "developed_fraction": 0.20,
        "impervious_of_developed": 0.0,
        "irrigation_af_per_acre_yr": 0.0,
        "recharge_af_per_acre_yr": 5.0,
        "flow_cfs_per_developed_acre": 0.005,
    },
}

TOKEN_NAMES = tuple(TOKEN_DEFS.keys())


@dataclass
class TokenGeometry:
    """Open geometry parameters — owned by the installation team."""

    domain_acres: float
    irrigation_baseline_mgd: float = 2744.47
    parcels_per_domain: int = 100
    token_intensity: float = 1.0

    @property
    def acres_per_token(self) -> float:
        return self.domain_acres / self.parcels_per_domain


def _one_token_deltas(
    token_type: str, geo: TokenGeometry,
) -> dict[str, float]:
    """Slider deltas produced by placing one token of *token_type*."""
    t = TOKEN_DEFS[token_type]
    acres = geo.acres_per_token * geo.token_intensity
    dev = t["developed_fraction"]

    population = acres * dev * t["people_per_developed_acre"]

    impervious_acres = acres * dev * t["impervious_of_developed"]
    impervious_pp = impervious_acres / geo.domain_acres * 100

    irr_af_yr = acres * dev * t["irrigation_af_per_acre_yr"]
    irr_mgd = irr_af_yr / AF_PER_MGD_YR
    irr_pct = irr_mgd / (geo.irrigation_baseline_mgd / 100)

    rech_af_yr = acres * dev * t["recharge_af_per_acre_yr"]
    rech_mgd = rech_af_yr / AF_PER_MGD_YR
    rech_pct = rech_mgd / (geo.irrigation_baseline_mgd / 100)

    flow_cfs = acres * dev * t["flow_cfs_per_developed_acre"]

    return {
        "population": population,
        "impervious_pct": impervious_pp,
        "irrigation_total_withdrawal_mgd": irr_pct - rech_pct,
        "_flow_cfs": flow_cfs,
    }


class TokenSet:
    """Tracks placed tokens and computes aggregate slider deltas.

    ``place`` and ``remove`` are the primary input contract.
    ``to_slider_deltas`` returns the aggregate effect of all placed tokens
    in the same units the stock-and-flow engine consumes.
    """

    def __init__(self, geometry: TokenGeometry):
        self.geometry = geometry
        self._placed: dict[tuple[str, int], bool] = {}
        self._cache: dict[str, float] | None = None

    def place(self, token_type: str, parcel_id: int) -> None:
        if token_type not in TOKEN_DEFS:
            raise ValueError(f"Unknown token type: {token_type!r}")
        self._placed[(token_type, parcel_id)] = True
        self._cache = None

    def remove(self, token_type: str, parcel_id: int) -> None:
        self._placed.pop((token_type, parcel_id), None)
        self._cache = None

    @property
    def placements(self) -> list[tuple[str, int]]:
        return list(self._placed.keys())

    def count(self, token_type: str | None = None) -> int:
        if token_type is None:
            return len(self._placed)
        return sum(1 for (tt, _) in self._placed if tt == token_type)

    def to_slider_deltas(self) -> dict[str, float]:
        """Sum all token effects into slider deltas.

        Keys match the slider names in ``structural_params.json``.
        The special key ``_flow_cfs`` carries direct streamflow from
        riparian restoration (added to the surface_water anomaly in
        the stock-and-flow step).
        """
        if self._cache is not None:
            return dict(self._cache)

        agg: dict[str, float] = {
            "population": 0.0,
            "impervious_pct": 0.0,
            "irrigation_total_withdrawal_mgd": 0.0,
            "_flow_cfs": 0.0,
        }
        for (tt, _) in self._placed:
            d = _one_token_deltas(tt, self.geometry)
            for k in agg:
                agg[k] += d.get(k, 0.0)

        self._cache = agg
        return dict(agg)

    def summary(self) -> dict[str, Any]:
        """Human-readable summary of current token state."""
        counts = {}
        for tt, _ in self._placed:
            counts[tt] = counts.get(tt, 0) + 1
        deltas = self.to_slider_deltas()
        return {
            "total_tokens": len(self._placed),
            "counts": counts,
            "acres_per_token": self.geometry.acres_per_token,
            "slider_deltas": {
                k: v for k, v in deltas.items() if not k.startswith("_")
            },
            "flow_cfs": deltas.get("_flow_cfs", 0.0),
        }
