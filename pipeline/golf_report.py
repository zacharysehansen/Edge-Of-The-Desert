"""Golf courses for the engine and the paper (golf rule, 2026-12-10).

Writes engine/golf_data.json (golf area and the three NDVI means), the macros in
publication/generated/golf_numbers.tex, and publication/generated/golf_courses.csv.
Prints the irrigation lever for the two economic scenarios that retire golf,
rebuilt on ADWR's golf line; engine/scenarios.json is updated from it.

Run: python -I pipeline/golf_report.py   (after pipeline/golf_data.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import golf_data as GD  # noqa: E402

GENERATED = ROOT / "publication" / "generated"
ENGINE = ROOT / "engine" / "golf_data.json"
ADWR = ROOT / "data" / "raw" / "v5" / "adwr_ama_supply_demand.csv"
COURSES_RETIRED, COURSES_AMA = 22, 38          # Tucson Weekly
OLD_GOLF_AF = 22 * 90 * 4.1                     # the earlier basis, 8,118 AF/yr
FARM_AF = 10_000 * 3.8                          # unchanged farm part


def mac(name: str, value) -> str:
    return f"\\newcommand{{\\Golf{name}}}{{{value}}}\n"


def adwr_golf_af() -> float:
    d = pd.read_csv(ADWR, encoding="utf-8-sig")
    g = d[(d.AMA == "TUCSON AMA") & (d["BUDGET ELEMENT"] == "Golf Courses") & d.YEAR.between(2020, 2024)]
    return float(g.groupby("YEAR").QUANTITY.sum().mean())


def main() -> None:
    rows, golf, date = GD.courses()
    ua_acres = GD.acres(GD.tucson())
    golf_acres = GD.acres(golf)
    n = pd.read_csv(GD.CSV).mean()
    share = COURSES_RETIRED / COURSES_AMA
    green = json.loads((ROOT / "engine" / "greenness_data.json").read_text())
    af_per_mgd = json.loads((ROOT / "engine" / "groundwater_data.json").read_text())["af_per_mgd"]
    golf_af = adwr_golf_af()
    out = {
        "_doc": "Golf courses in Tucson's 2020 urban area (OpenStreetMap) and mean May-October NDVI 2020-24 "
                "over them, over Annual NLCD shrub/scrub (desert) and developed medium/high (built) pixels. "
                "Written by pipeline/golf_report.py.",
        "osm_date": date, "courses": len(rows), "golf_acres": golf_acres, "urban_area_acres": ua_acres,
        "golf_ndvi": float(n.golf), "desert_ndvi": float(n.desert), "built_ndvi": float(n.built),
        "retire_share": share, "adwr_golf_af": golf_af,
    }
    ENGINE.write_text(json.dumps(out, indent=1))
    pd.DataFrame(rows).sort_values("acres", ascending=False).to_csv(GENERATED / "golf_courses.csv", index=False,
                                                                     float_format="%.1f")

    def change(to: float) -> float:
        """Index points at full strength."""
        return 100 * share * golf_acres / ua_acres * (to - n.golf) / green["ndvi0"]

    new_mgd = -(golf_af + FARM_AF) / af_per_mgd
    o = "% Written by pipeline/golf_report.py. Do not edit.\n"
    o += mac("AdwrAf", f"{golf_af:,.0f}") + mac("OldAf", f"{OLD_GOLF_AF:,.0f}")
    o += mac("Courses", len(rows)) + mac("Acres", f"{golf_acres:,.0f}")
    o += mac("AreaPct", f"{100 * golf_acres / ua_acres:.1f}") + mac("OsmDate", date[:10])
    o += mac("Ndvi", f"{n.golf:.2f}") + mac("DesertNdvi", f"{n.desert:.2f}") + mac("BuiltNdvi", f"{n.built:.2f}")
    o += mac("CityNdvi", f"{n.city:.2f}")
    o += mac("RetiredAcres", f"{share * golf_acres:,.0f}")
    o += mac("DesertChange", f"{change(n.desert):.1f}") + mac("BuiltChange", f"{change(n.built):.1f}")
    o += mac("RetiredAfTotal", f"{golf_af + FARM_AF:,.0f}") + mac("OldAfTotal", f"{OLD_GOLF_AF + FARM_AF:,.0f}")
    (GENERATED / "golf_numbers.tex").write_text(o)
    print(o)
    print("irrigation_mgd for E-4 and E-5:", round(new_mgd, 3))


if __name__ == "__main__":
    main()
