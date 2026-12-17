# Disha Remote-Sensing Enhancement — Progress

## Completed in this working copy
- Existing Sentinel-1 weekly product re-derived with plot-relative baselines, robust z-scores, ~28-day changes, and a relative SAR moisture-change score.
- Weekly Sentinel-2 NDVI/NDWI anomaly table created using plot x calendar-month historical baselines.
- Landsat thermal anomaly table created using plot x calendar-month historical baselines.
- Landsat thermal coverage audit created for all 80 plots.
- Existing source CSVs were not overwritten.

## Next step
Run `14_disha_s2_rededge_s2cloudless.py` on the user's Earth Engine-enabled machine. It creates a parallel Sentinel-2 monthly product using `COPERNICUS/S2_SR_HARMONIZED` + `COPERNICUS/S2_CLOUD_PROBABILITY`, including NDVI/NDWI consistency fields and NDRE candidates based on B8A/B5, B8A/B6 and B8A/B7.

Do not replace the original `ndvi_ndwi_monthly.csv` until the two products are compared.
