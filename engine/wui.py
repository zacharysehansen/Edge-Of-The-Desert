"""WUI exposure geometry — PHASE4.md §10, ticket 17.

Pure geometric readout: how much of the current development footprint
sits within 1 km of burnable fuel.  No fire probability is modelled —
this is area-at-risk, computed from the NLCD fractional-impervious
product and the token set.

Precomputed from 2023 NLCD for the Tucson basin (Pima County bbox):
  92.5% of developed area is within 1 km of burnable fuel (impervious=0),
  computed via binary dilation of the burnable mask at 30 m resolution.
  In a desert city that's almost entirely surrounded by wildland, this
  fraction is physically unsurprising.

When a development token (subdivision, dense_infill) is placed, the
readout reports how many of those token acres and estimated structures
sit inside the WUI.  Restorative tokens (recharge_basin, riparian_restoration)
add vegetation and thus slightly increase the burnable interface but
are not development — they carry no structures-at-risk.
"""

from __future__ import annotations

from engine.tokens import TOKEN_DEFS, TokenGeometry, TokenSet

WUI_FRACTION_OF_DEVELOPMENT = 0.925
PERSONS_PER_HOUSEHOLD = 2.53


def wui_exposure(token_set: TokenSet) -> dict:
    """Compute WUI exposure for the current token configuration.

    Returns a dict with:
      - wui_acres: developed acres within 1 km of burnable fuel
      - total_developed_acres: total developed acres from tokens
      - structures_exposed: estimated structures in the WUI
      - wui_fraction: fraction of development in WUI (fixed landscape parameter)
      - token_breakdown: per-token-type WUI exposure
    """
    geo = token_set.geometry
    breakdown: dict[str, dict] = {}
    total_dev_acres = 0.0
    total_people = 0.0

    for (tt, pid) in token_set.placements:
        t = TOKEN_DEFS[tt]
        acres = geo.acres_per_token * geo.token_intensity
        dev_acres = acres * t["developed_fraction"]
        people = dev_acres * t["people_per_developed_acre"]

        if tt not in breakdown:
            breakdown[tt] = {
                "count": 0,
                "developed_acres": 0.0,
                "people": 0.0,
            }
        breakdown[tt]["count"] += 1
        breakdown[tt]["developed_acres"] += dev_acres
        breakdown[tt]["people"] += people

        total_dev_acres += dev_acres
        total_people += people

    wui_acres = total_dev_acres * WUI_FRACTION_OF_DEVELOPMENT
    structures = total_people / PERSONS_PER_HOUSEHOLD

    for tt in breakdown:
        bd = breakdown[tt]
        bd["wui_acres"] = bd["developed_acres"] * WUI_FRACTION_OF_DEVELOPMENT
        bd["structures_exposed"] = (
            bd["people"] / PERSONS_PER_HOUSEHOLD * WUI_FRACTION_OF_DEVELOPMENT
        )

    return {
        "wui_acres": wui_acres,
        "total_developed_acres": total_dev_acres,
        "structures_exposed": structures * WUI_FRACTION_OF_DEVELOPMENT,
        "total_structures": structures,
        "wui_fraction": WUI_FRACTION_OF_DEVELOPMENT,
        "token_breakdown": breakdown,
    }
