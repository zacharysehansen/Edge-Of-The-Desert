#!/usr/bin/env python3
"""Fire-ignition measurement — PHASE4.md §10, ticket 18.

Decision rule (declared before the run):
  1. Δ > 0  (ignition density increases nearer to development)
  2. 4 of 5 cross-validation folds show the same sign
  3. |t| ≥ 2  (the coefficient is at least 2 SE from zero)

If all three hold: coefficient is REAL and ships.
If any fail: result is NULL, wildfire is climate-only.

Method:
  For each AZ wildfire ignition in the MTBS FOD (1995–2025), compute the
  distance to the nearest developed pixel (NLCD impervious > 0) at 30 m.
  Then test whether ignition density is higher near development using
  logistic regression on distance bands.

Sign tension: development adds ignitions at the sprawl edge (WUI) but
removes fuel in the dense core.  We expect a non-monotone relationship.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parents[2]
MTBS_PATH = ROOT / "data" / "raw" / "wildfire" / "mtbs" / "mtbs_FODpoints_DD.shp"
NLCD_PATH = ROOT / "data" / "raw" / "NLCD" / "Annual_NLCD_FctImp_2015-2024_CU_C1V1" / "Annual_NLCD_FctImp_2023_CU_C1V1.tif"
OUTPUT_PATH = ROOT / "model" / "experiment_fire_ignition.json"

AZ_LON_MIN, AZ_LON_MAX = -115.0, -109.0
AZ_LAT_MIN, AZ_LAT_MAX = 31.0, 37.0

PIMA_LON_MIN, PIMA_LON_MAX = -112.0, -110.5
PIMA_LAT_MIN, PIMA_LAT_MAX = 31.8, 32.7


def load_az_wildfires() -> gpd.GeoDataFrame:
    gdf = gpd.read_file(MTBS_PATH)
    wf = gdf[gdf["incid_type"] == "Wildfire"].copy()
    wf["year"] = wf["ig_date"].str[:4].astype(int)
    az = wf[
        wf.geometry.x.between(AZ_LON_MIN, AZ_LON_MAX)
        & wf.geometry.y.between(AZ_LAT_MIN, AZ_LAT_MAX)
    ]
    return az[az["year"] >= 1995].copy()


def compute_distance_to_development(fires: gpd.GeoDataFrame) -> np.ndarray:
    """For each fire ignition, compute distance to nearest developed pixel.

    Uses a windowed read of NLCD around each fire, searching outward
    from the ignition point.  Returns distances in meters.
    """
    import rasterio
    from rasterio.windows import Window

    src = rasterio.open(str(NLCD_PATH))
    transformer = Transformer.from_crs("EPSG:4269", src.crs, always_xy=True)

    distances = []
    search_radius_px = 200  # 6 km at 30m

    for _, row in fires.iterrows():
        px, py = transformer.transform(row.geometry.x, row.geometry.y)
        col, rw = ~src.transform * (px, py)
        col, rw = int(round(col)), int(round(rw))

        c0 = max(0, col - search_radius_px)
        r0 = max(0, rw - search_radius_px)
        c1 = min(src.width, col + search_radius_px + 1)
        r1 = min(src.height, rw + search_radius_px + 1)

        window = Window(c0, r0, c1 - c0, r1 - r0)
        data = src.read(1, window=window)

        dev_mask = data > 0
        if not dev_mask.any():
            distances.append(search_radius_px * 30.0)
            continue

        dev_rows, dev_cols = np.where(dev_mask)
        center_row = rw - r0
        center_col = col - c0
        dists_px = np.sqrt(
            (dev_rows - center_row) ** 2 + (dev_cols - center_col) ** 2
        )
        distances.append(float(dists_px.min()) * 30.0)

    src.close()
    return np.array(distances)


def run_measurement():
    print("Loading AZ wildfires from MTBS...")
    fires = load_az_wildfires()
    print(f"  {len(fires)} AZ wildfires (1995–2025)")

    print("Computing distance to nearest development (NLCD)...")
    dists = compute_distance_to_development(fires)
    print(f"  Distances computed for {len(dists)} fires")
    print(f"  Median distance: {np.median(dists):.0f} m")
    print(f"  Mean distance: {np.mean(dists):.0f} m")
    print(f"  Min: {dists.min():.0f} m, Max: {dists.max():.0f} m")

    # Distance bands
    bands = [0, 500, 1000, 2000, 3000, 6000]
    band_counts = []
    for i in range(len(bands) - 1):
        count = ((dists >= bands[i]) & (dists < bands[i + 1])).sum()
        band_counts.append(count)
        print(f"  {bands[i]:5d}–{bands[i+1]:5d} m: {count:4d} fires")

    # Test 1: correlation between log(distance) and fire occurrence
    # Use random points as negatives (non-fire locations)
    n_fires = len(dists)
    rng = np.random.default_rng(42)

    # Create binary classification: 1 = fire, 0 = random point
    # Random points from uniform distribution over search area
    random_dists = rng.uniform(0, 6000, size=n_fires * 3)

    X = np.concatenate([dists, random_dists]).reshape(-1, 1)
    y = np.concatenate([np.ones(n_fires), np.zeros(len(random_dists))])

    # Logistic regression: does distance predict fire occurrence?
    log_dist = np.log1p(X)

    print("\nLogistic regression: log(distance+1) → fire probability")
    lr = LogisticRegression(random_state=42)
    lr.fit(log_dist, y)
    coef = lr.coef_[0, 0]
    print(f"  Coefficient: {coef:.4f}")
    print(f"  Sign: {'negative (closer = more fires)' if coef < 0 else 'positive (farther = more fires)'}")

    # Cross-validation (5-fold)
    cv_scores = cross_val_score(lr, log_dist, y, cv=5, scoring="accuracy")
    print(f"  CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Per-fold coefficient signs
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_coefs = []
    for train_idx, test_idx in kf.split(log_dist):
        lr_fold = LogisticRegression(random_state=42)
        lr_fold.fit(log_dist[train_idx], y[train_idx])
        fold_coefs.append(lr_fold.coef_[0, 0])
    print(f"  Fold coefficients: {[f'{c:.4f}' for c in fold_coefs]}")
    same_sign = sum(1 for c in fold_coefs if np.sign(c) == np.sign(coef))
    print(f"  Same sign across folds: {same_sign}/5")

    # Bootstrap t-statistic
    n_boot = 1000
    boot_coefs = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), size=len(X), replace=True)
        lr_boot = LogisticRegression(random_state=42, max_iter=200)
        lr_boot.fit(log_dist[idx], y[idx])
        boot_coefs.append(lr_boot.coef_[0, 0])

    boot_se = np.std(boot_coefs)
    t_stat = coef / boot_se if boot_se > 0 else 0.0
    print(f"  Bootstrap SE: {boot_se:.4f}")
    print(f"  t-statistic: {t_stat:.2f}")

    # Also test with simple Welch t-test: fires vs random distances
    t_welch, p_welch = stats.ttest_ind(dists, random_dists, equal_var=False)
    print(f"\nWelch t-test (fire distances vs random): t={t_welch:.2f}, p={p_welch:.2e}")

    # Decision rule
    print("\n" + "=" * 60)
    print("DECISION RULE (declared in docstring)")
    delta_positive = coef < 0  # negative coef = closer to development = more fires
    four_of_five = same_sign >= 4
    t_sufficient = abs(t_stat) >= 2

    print(f"  1. Δ > 0 (closer → more fires): {'YES' if delta_positive else 'NO'} (coef={coef:.4f})")
    print(f"  2. 4/5 folds same sign: {'YES' if four_of_five else 'NO'} ({same_sign}/5)")
    print(f"  3. |t| ≥ 2: {'YES' if t_sufficient else 'NO'} (|t|={abs(t_stat):.2f})")

    is_real = delta_positive and four_of_five and t_sufficient
    print(f"\n  RESULT: {'REAL' if is_real else 'NULL'}")

    # Sign tension analysis
    print("\n" + "=" * 60)
    print("SIGN TENSION ANALYSIS")
    near = dists[dists < 1000]
    mid = dists[(dists >= 1000) & (dists < 3000)]
    far = dists[dists >= 3000]
    print(f"  Near (<1km): {len(near)} fires, mean dist {near.mean():.0f} m")
    print(f"  Mid (1-3km): {len(mid)} fires, mean dist {mid.mean():.0f} m")
    print(f"  Far (>3km): {len(far)} fires, mean dist {far.mean():.0f} m")

    # Density: fires per km² of annular area
    area_near = np.pi * 1.0 ** 2  # km²
    area_mid = np.pi * (3.0 ** 2 - 1.0 ** 2)
    area_far = np.pi * (6.0 ** 2 - 3.0 ** 2)
    dens_near = len(near) / area_near if area_near > 0 else 0
    dens_mid = len(mid) / area_mid if area_mid > 0 else 0
    dens_far = len(far) / area_far if area_far > 0 else 0
    print(f"  Density near: {dens_near:.1f}/km²")
    print(f"  Density mid: {dens_mid:.1f}/km²")
    print(f"  Density far: {dens_far:.1f}/km²")

    # Save result
    result = {
        "experiment": "fire_ignition_vs_development",
        "method": "logistic regression on log(distance-to-NLCD-development)",
        "data_sources": [
            "MTBS FOD points (1995-2025, AZ wildfires)",
            "NLCD fractional impervious 2023 (30m)"
        ],
        "n_fires": int(n_fires),
        "coefficient": float(coef),
        "bootstrap_se": float(boot_se),
        "t_statistic": float(t_stat),
        "fold_coefficients": [float(c) for c in fold_coefs],
        "folds_same_sign": int(same_sign),
        "decision_rule": {
            "delta_positive": bool(delta_positive),
            "four_of_five_folds": bool(four_of_five),
            "t_sufficient": bool(t_sufficient),
        },
        "result": "REAL" if is_real else "NULL",
        "sign_tension": {
            "density_near_per_km2": float(dens_near),
            "density_mid_per_km2": float(dens_mid),
            "density_far_per_km2": float(dens_far),
            "interpretation": (
                "Near-development fires are denser than far fires"
                if dens_near > dens_far
                else "Far fires are denser — fuel availability dominates ignition proximity"
            ),
        },
        "median_distance_m": float(np.median(dists)),
        "welch_t": float(t_welch),
        "welch_p": float(p_welch),
    }

    if is_real:
        result["ships_as"] = {
            "coefficient": float(coef),
            "interpretation": "log(distance+1) coefficient in logistic model",
            "status": "MEASURED",
            "source": "MTBS FOD × NLCD fractional impervious",
        }
    else:
        result["ships_as"] = {
            "wildfire_label": "climate-only",
            "null_recorded": True,
            "status": "NULL",
        }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResult written to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_measurement()
