"""Eleventh revision: farm and town pumping placed by zone from AZ-Hydro's 2 km rasters.

Run with  python -m pipeline.revision11_report  (after azhydro_zones).

RULE, fixed before the run (2026-12-21).

Why. The stand in (two zone budget on the tenth revision's inputs) still rises
too far in Avra Valley over 2011 to 2024 (criterion one fails there). Since the
tenth revision, Tucson Water's Clearwater recovery in Avra Valley is ADWR's
record, but every other sector's test year pumping is still ADWR's yearly AMA
total split among the zones by that sector's 2006 to 2010 shares in ADWR's
model. Pumping by well was requested from ADWR on 2026-12-07 and is not
expected (user, 2026-12-21). The eighth revision moved pumping by AZ-Hydro's
subbasin shares, but the Avra Valley subbasin is not the recharge zone, and the
tenth revision dropped that move.

Data. AZ-Hydro (Majumdar and others 2026, Zenodo 10.5281/zenodo.19057935,
CC BY 4.0), per year rasters of groundwater pumping in acre feet on a 2 km grid,
Total_GW and Irrigation_GW (band 1, the estimate), 1984 to 2024, from the
headline archive (pipeline/azhydro_zones.py reads them into
data/raw/v5/azhydro/zone_shares.csv). A cell belongs to the zone its center
falls in (pipeline/zones.geojson). Non irrigation pumping is Total_GW less
Irrigation_GW. Before this rule was written no raster had been read and no
water levels were run.

Change. For each test year y and each sector group k, agriculture (Irrigation
rasters) and town pumping other than recovery, meaning municipal and
industrial other (non irrigation rasters): with P_k(y) the sector's pumping in
the three zones in the stresses (pipeline/test_years_report), r_k(y) the
recharge zone's share of it, a_k(y) AZ-Hydro's recharge zone share of the
group's pumping in the three zones and a0_k its mean over 2006 to 2010, the
recharge zone pumps max(0, min(1, r_k(y) + a_k(y) - a0_k)) P_k(y) of the
sector and the urban and river zones share the rest in their present ratio for
that sector and year. Recovery pumping (the tenth revision's records), mining,
pumping outside the zones and every recharge term are unchanged. The
calibration years are unchanged, so the parameters are the two zone budget's
(asserted).

Adoption. The eleventh revision replaces the tenth's inputs under the two zone
stand in only if all of these hold, scored as pipeline/two_zone_check scores
it. (1) Criteria two and four pass. (2) Avra Valley's yearly root mean square
error over the test years is lower than the tenth's. (3) The city's is no more
than 10 percent above the tenth's. Criterion one and the gravity statistic are
reported, not required. If adopted, the engine's 2020 to 2024 base terms are
rebuilt from these inputs (engine_data_report), and the ensemble is rerun.

Writes publication/generated/revision11_scores.csv and revision11_pumping.csv.
"""
