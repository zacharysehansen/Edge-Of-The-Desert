"""
groundwater_basins.py
---------------------
Which basins are the groundwater index wells actually in? (PHASE3_PLAN.md §36.)

§28-§29 described the Cochise index as "the Willcox and Douglas basins, agricultural
pumping". Nobody had put the wells on a map. This script does, and then asks what the
basin assignment does to the one Layer 2 constant that was reasoned from it
(`cochise_municipal_to_irrigation_share`, cochise_share.py).

  1. Locates every well in the daily pull. Coordinates are decoded from the 15-digit
     USGS site number (DDMMSS + DDDMMSS + sequence), which records the well's position
     to the second when the site was established. No network.
  2. Assigns each well to its WBD HUC8 and HUC12 (data/raw/wbd), and measures the
     distance from the index wells to the Willcox Playa and Whitewater Draw HUC8s, so a
     decoding error of a few hundred metres cannot change the answer.
  3. Summarises the index wells' depth to water (shallow alluvial vs regional aquifer)
     and counts nested sites (several wells at one location = piezometer transects).
  4. Splits Cochise County's HUC12 irrigation and public-supply withdrawals by HUC8,
     with the same county assignment as cochise_share.py, and recomputes the municipal
     to irrigation ratio for the basins the wells are actually in.

Changes nothing that ships. Writes model/groundwater_basins.json.

Run:
    python scripts/phase3/groundwater_basins.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "phase1"))
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))

import cochise_share  # noqa: E402
from phase1 import irrigation as irr  # noqa: E402
from phase1 import public_supply as ps  # noqa: E402

DAILY = ROOT / "data" / "Final" / "groundwater_levels_daily_2000_2020.csv"
WBD15 = ROOT / "data" / "raw" / "wbd" / "WBD_15_HU2_GDB.gdb"
WBD14 = ROOT / "data" / "raw" / "wbd" / "WBD_14_HU2_GDB.gdb"
OUTPUT = ROOT / "model" / "groundwater_basins.json"

DEPTH_CD = "72019"
MIN_MONTHS_PER_WELL = 24  # groundwater_levels.py
COCHISE = "04003"
SAN_PEDRO = ["15050202", "15050203"]
NAMED = {
    "15050202": "Upper San Pedro",
    "15050203": "Lower San Pedro",
    "15050201": "Willcox Playa",
    "15080301": "Whitewater Draw (Douglas basin)",
    "15080302": "San Bernardino Valley",
}
UTM12 = 26912


def decode_site(site_no: str) -> tuple[float, float]:
    lat = int(site_no[0:2]) + int(site_no[2:4]) / 60 + int(site_no[4:6]) / 3600
    lon = int(site_no[6:9]) + int(site_no[9:11]) / 60 + int(site_no[11:13]) / 3600
    return lat, -lon


def wells() -> pd.DataFrame:
    d = pd.read_csv(DAILY, dtype={"site_no": str, "param_cd": str, "county_fips": str},
                    parse_dates=["datetime"])
    d = d[d["param_cd"] == DEPTH_CD].copy()
    d["ym"] = d["datetime"].dt.to_period("M")
    wm = d.groupby(["site_no", "ym"])["value"].mean().reset_index()
    w = wm.groupby("site_no").agg(n_months=("ym", "size"), median_depth_ft=("value", "median"))
    w["county"] = d.groupby("site_no")["county_fips"].first()
    w[["lat", "lon"]] = [decode_site(s) for s in w.index]
    ok = w["n_months"] >= MIN_MONTHS_PER_WELL
    w["role"] = np.where(~ok, "dropped", np.where(w["county"] == COCHISE, "index", "blend"))
    return w.reset_index()


def attach_huc(w: pd.DataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    g = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w["lon"], w["lat"]), crs=4326)
    h8 = pd.concat([gpd.read_file(p, layer="WBDHU8", columns=["huc8", "name"]) for p in (WBD14, WBD15)])
    h12 = pd.concat([gpd.read_file(p, layer="WBDHU12", columns=["huc12", "name"]) for p in (WBD14, WBD15)])
    h8 = gpd.GeoDataFrame(h8, crs=h8.crs).to_crs(4326)
    h12 = gpd.GeoDataFrame(h12, crs=h12.crs).to_crs(4326)
    g = gpd.sjoin(g, h8.rename(columns={"name": "huc8_name"}), how="left", predicate="within").drop(columns="index_right")
    g = gpd.sjoin(g, h12.rename(columns={"name": "huc12_name"}), how="left", predicate="within").drop(columns="index_right")
    return g, h8


def withdrawal_split() -> dict:
    county_of = cochise_share.huc12_county()
    out = {}
    for mod, label in [(irr, "irrigation"), (ps, "public_supply")]:
        frame = mod._load_raw(mod.INPUT_FILE)
        regional = list(mod._get_regional_huc12_columns(mod._identify_huc12_columns(frame)))
        v = frame[regional].replace(list(getattr(mod, "NODATA_SENTINELS", [])), np.nan).mean()
        code = pd.Series({c: str(c).strip().zfill(12) for c in regional})
        h8 = code.str[:8]
        cty = code.map(lambda c: county_of.get(c))
        total, coch = float(v.sum()), float(v[cty == COCHISE].sum())
        basins = {}
        for k, name in NAMED.items():
            m = h8 == k
            basins[name] = {
                "huc8": k,
                "mgd_all": float(v[m].sum()),
                "mgd_in_cochise": float(v[m & (cty == COCHISE)].sum()),
                "share_of_cochise": float(v[m & (cty == COCHISE)].sum() / coch),
                "share_of_region": float(v[m].sum() / total),
            }
        sp = h8.isin(SAN_PEDRO)
        out[label] = {
            "regional_mgd": total,
            "cochise_mgd": coch,
            "cochise_share_of_region": coch / total,
            "san_pedro_share_of_region": float(v[sp].sum() / total),
            "san_pedro_cochise_part_share_of_region": float(v[sp & (cty == COCHISE)].sum() / total),
            "by_basin": basins,
        }
    i, p = out["irrigation"], out["public_supply"]
    out["municipal_to_irrigation_ratio"] = {
        "shipped_cochise_county": p["cochise_share_of_region"] / i["cochise_share_of_region"],
        "san_pedro_huc8s": p["san_pedro_share_of_region"] / i["san_pedro_share_of_region"],
        "san_pedro_cochise_part": p["san_pedro_cochise_part_share_of_region"]
        / i["san_pedro_cochise_part_share_of_region"],
    }
    return out


def main() -> None:
    w = wells()
    g, h8 = attach_huc(w)
    idx = g[g["role"] == "index"]

    utm = idx.to_crs(UTM12)
    h8u = h8.to_crs(UTM12)
    distance = {}
    for k in ("15050201", "15080301"):
        poly = h8u[h8u["huc8"] == k].geometry.union_all()
        dk = utm.distance(poly) / 1000
        distance[NAMED[k]] = {"nearest_km": round(float(dk.min()), 1), "median_km": round(float(dk.median()), 1)}

    out = {
        "wells_by_role_and_huc8": {
            f"{r}|{h}": int(n) for (r, h), n in g.groupby(["role", "huc8_name"]).size().items()
        },
        "index_wells": int(len(idx)),
        "index_wells_in_san_pedro": int(idx["huc8"].isin(SAN_PEDRO).sum()),
        "index_wells_in_willcox_or_douglas": int(idx["huc8"].isin(["15050201", "15080301"]).sum()),
        "index_distance_to_basin_km": distance,
        "index_depth_ft": {
            "median_of_well_medians": float(idx["median_depth_ft"].median()),
            "wells_under_50ft": int((idx["median_depth_ft"] < 50).sum()),
            "wells_over_100ft": int((idx["median_depth_ft"] > 100).sum()),
        },
        "index_nested_sites": int(idx["site_no"].str[:13].value_counts().gt(1).sum()),
        "index_lat_range": [float(idx["lat"].min()), float(idx["lat"].max())],
        "index_lon_range": [float(idx["lon"].min()), float(idx["lon"].max())],
        "withdrawals": withdrawal_split(),
        "wells": g.drop(columns="geometry").to_dict(orient="records"),
    }
    OUTPUT.write_text(json.dumps(out, indent=2, default=str))

    print(f"index wells {out['index_wells']}: San Pedro {out['index_wells_in_san_pedro']}, "
          f"Willcox/Douglas {out['index_wells_in_willcox_or_douglas']}")
    print("distance to basin:", distance)
    print("depth:", out["index_depth_ft"], " nested sites:", out["index_nested_sites"])
    for lab in ("irrigation", "public_supply"):
        x = out["withdrawals"][lab]
        print(f"{lab}: " + ", ".join(f"{n} {b['share_of_cochise']:.3f}" for n, b in x["by_basin"].items())
              + " (share of Cochise)")
    print("municipal/irrigation ratio:", {k: round(v, 3) for k, v in out["withdrawals"]["municipal_to_irrigation_ratio"].items()})
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
