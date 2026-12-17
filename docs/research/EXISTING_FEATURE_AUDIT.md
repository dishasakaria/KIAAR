# KIAAR Existing Feature, Script, and Pipeline Audit

**Audit Scope:** All 65 root-level research scripts (`01_`–`55_`, `disha_gdd_qc.py`, `disha_proxy_feature_test.py`), `data/processed/` outputs, unscripted root datasets, and the four subprojects (`WeatherStation/`, `SmartCane_Camera/`, `SmartCane/`, `Smart-Cane-Backend-`).  
**Repository Rules Observed:** Read-only research audit; no existing files, datasets, or pipelines were modified, moved, or deleted.

---

## Status Classification Key

All components across this document and companion research catalogs are strictly categorized into one of five states:

| Tag | Meaning |
| :--- | :--- |
| **`[IMPLEMENTED]`** | Executed in code with verified outputs currently present on disk and documented provenance. |
| **`[EXTRACTED-UNDOCUMENTED]`** | Exists on disk in `data/processed/` or project root, **lacking** its upstream generating script or metadata provenance. |
| **`[AVAILABLE-NOT-INTEGRATED]`** | Code written and/or partial data extracted in root or subprojects (`WeatherStation`, `SmartCane`, `Smart-Cane-Backend-`), not connected to the canonical causal pipeline. |
| **`[PROPOSED-EXTRACTION]`** | External public data or established satellite indices identified for addition in the unified pipeline. |
| **`[PROPOSED-RESEARCH]`** | Novel sugarcane phenology, multi-sensor water stress, or stage-aware irrigation indices designed for original investigation. |

---

## 1. Critical Architectural & Provenance Findings

1. **Simulated Target vs. Real-World Ground Truth:** Every root ML benchmark (`35_`–`55_`, plus legacy `04a_`) trains and evaluates against **`depletion_mm`** computed by the FAO-56 soil water balance simulation in [`03d_water_balance.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/03d_water_balance.py). Zero field-measured volumetric soil moisture, irrigation event logs, planting/ratoon registers, or harvest yield records are present in the root pipeline.
2. **Broken & Missing Execution Links in Early Pipeline:**
   - Missing raw shapefile directory `data/raw/shapefiles_2018_19/` referenced in [`01_clean_boundaries.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/01_clean_boundaries.py). Only cleaned outputs (`plots_master.gpkg`, `plots_master.geojson`, `plots_summary.csv`) exist alongside separate raw shapefiles in [`new-2020 - Copy/`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/new-2020%20-%20Copy/) (81 rows) and [`KIAAR_Cleaned_Farm_Boundaries/`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/KIAAR_Cleaned_Farm_Boundaries/) (80 rows / 79 unique `ID`s; see `BE8`/`NH4` ambiguity documented in [`KIAAR_Master_Dataset_Catalog 2.xlsx`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/KIAAR_Master_Dataset_Catalog%202.xlsx)).
   - Unexecuted scripts whose outputs are `[MISSING]`: [`02e_fetch_landsat_optical.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/02e_fetch_landsat_optical.py), [`02f_extract_terrain.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/02f_extract_terrain.py), [`04a_build_ml_dataset.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/04a_build_ml_dataset.py), [`05_fetch_weather_forecast.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/05_fetch_weather_forecast.py), [`09_growth_predictions_export.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/09_growth_predictions_export.py), [`10_growth_health_score.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/10_growth_health_score.py), [`12_crop_growth_index_final.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/12_crop_growth_index_final.py), [`31_disha_temporal_irrigation_features.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/31_disha_temporal_irrigation_features.py), and [`55_disha_temporal_ablation.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/55_disha_temporal_ablation.py). [`46_disha_target_dependency_audit.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/46_disha_target_dependency_audit.py) is an empty 0-byte file.
   - [`11_fetch_new_sources.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/11_fetch_new_sources.py) failed to write `data/processed/sentinel2_lai_monthly.csv`, blocking `12_` and `16_`; fixed later by [`17_disha_s2_lai_fixed.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/17_disha_s2_lai_fixed.py) writing `disha_s2_lai_monthly.csv`.
3. **Orphan / `[EXTRACTED-UNDOCUMENTED]` Artifacts (Missing Generating Scripts):**
   - [`Farm_Weather_2024.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/Farm_Weather_2024.csv) (219.36 MB, 702,720 hourly rows across 80 farms for 2024; appears ERA5-Land derived with `Wind_U`/`Wind_V`/`SoilTemperature`/`SoilMoisture`/`VPD`). No root script generates or ingests it.
   - [`Farm_Features_Final.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/Farm_Features_Final.csv) (80 rows × 17 cols; `NDVI, EVI, SAVI, GNDVI, NDWI, NDMI, MSAVI, BSI, NDRE, Elevation, Slope, Aspect` with legacy `0_Bisnal_farm_18_19` IDs). Notice `NDWI == -GNDVI` numerically (`McFeeters (B3-B8)/(B3+B8)`), distinct from `NDMI`. No root script generates or ingests it.
   - [`landsat_lst_observations.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/data/processed/landsat_lst_observations.csv) (2,294 rows × 24 cols; `L8`/`L9` `L2SP` LST with `tair_source` and initial `cwsi`). The upstream GEE fetcher script is absent; [`08_landsat_thermal_cwsi.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/08_landsat_thermal_cwsi.py) was later rewritten to *read* this file and produce `landsat_thermal_enhanced.csv`.
   - Legacy cycle/planting files ([`planting_dates_inferred.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/data/processed/planting_dates_inferred.csv), `crop_cycles_inferred.csv`, `crop_cycles_inferred_v2.csv`, `crop_cycles_inferred_v3.csv`) and `disha_proxy_feature_test.csv` / `disha_proxy_feature_importance.csv` remain from earlier script iterations prior to `05b` (`v4`) and `disha_proxy_feature_test_v2.csv` (which is 2 bytes / empty).
   - Missing legacy references in Excel sheets/docs: `real_farm_master.csv` and `MODEL_CARD.md` do not exist anywhere in the workspace.
4. **Temporal & Cross-Plot Leakage Remediations (`35_`–`43_` vs. `44_`–`54_`):**
   - [`08_landsat_thermal_cwsi.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/08_landsat_thermal_cwsi.py) and [`13_disha_phase1_derived_features.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/13_disha_phase1_derived_features.py) / [`27_disha_sar_features_final.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/27_disha_sar_features_final.py) compute full-dataset (non-causal) baselines/percentiles for `cwsi_relative`, `thermal_stress_percentile`, and `sar_vv_robust_z`. Benchmarks [`35_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/35_disha_full_feature_benchmark.py)–[`40_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/40_disha_irrigation_threshold_analysis.py), [`42_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/42_disha_temporal_drift_audit.py), and [`43_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/43_disha_full65_nested_benchmark.py) use that leaking table (`disha_feature_universe.csv`).
   - [`44_disha_causal_normalization.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/44_disha_causal_normalization.py) fixed this via strictly causal expanding-window history (`t < t_obs`), producing `disha_feature_universe_causal.csv`, and [`50_disha_feature_manifest.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/50_disha_feature_manifest.py) froze 61 causal baseline features (`cwsi_relative` dropped). On forward-year validation ([`41_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/41_disha_time_aware_validation.py) / [`50_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/50_disha_feature_manifest.py)), pooled performance is modest (`RMSE = 22.13 mm`, `R² = 0.144`, `ROC-AUC = 0.754`, `PR-AUC = 0.523`).

---

## 2. Complete End-to-End Dependency Map

```mermaid
flowchart TD
    %% Raw & External Sources
    RAW_SHP["data/raw/shapefiles_2018_19/ [MISSING]"] -.-> S01["01_clean_boundaries.py"]
    S01 --> PLOTS["plots_master.gpkg / .geojson / plots_summary.csv"]

    NP["NASA POWER REST"] --> S02A["02a_fetch_weather_soil.py"]
    SG["ISRIC SoilGrids WCS"] --> S02A
    PLOTS --> S02A
    S02A --> WD["weather_daily.csv"]
    S02A --> SP["soil_properties.csv"]

    GEE_S2_OLD["GEE S2_SR_HARMONIZED QA60 10m"] --> S02B["02b_fetch_satellite.py"]
    PLOTS --> S02B
    S02B --> S2_MON["ndvi_ndwi_monthly.csv"]

    PLOTS & WD & SP & S2_MON --> S02C["02c_merge_and_validate.py"]
    S02C --> MD["master_daily.csv (94 cols, 204,560 rows)"]

    GEE_S2_WK["GEE S2_SR + S2_CLOUD_PROB <40% 10m"] --> S05A["05a_fetch_weekly_phenology.py"]
    S05A --> S2_WK["ndvi_ndwi_weekly_phenology.csv"]
    S05A --> S05B["05b_reconstruct_crop_cycles.py"]
    S05B --> CYC4["crop_cycles_inferred_v4.csv"] --> S05C["05c_qc_crop_cycles.py"] --> CYC_GDD["crop_cycles_gdd_ready.csv"]

    MD --> S03A["03a_compute_eto.py (in-place)"] --> S03B["03b_compute_kc_etc.py (in-place)"] --> S03C["03c_soil_hydraulic_params.py (in-place)"] --> S03D["03d_water_balance.py (target: depletion_mm)"]
    MD & CYC_GDD --> S06["06_compute_gdd.py (in-place)"] --> S07["07_growth_stage_model.py (in-place)"]

    S03D --> S03E["03e_plot_sanity_check.py (1 PNG)"]
    S03D --> S04A["04a_build_ml_dataset.py [OUTPUT MISSING]"]
    S07 --> S09["09_ / 10_ [OUTPUTS MISSING]"]

    %% Parallel Extraction Branches
    GEE_S1["GEE COPERNICUS/S1_GRD 10m (DESCENDING)"] --> S02D["02d_fetch_sentinel1.py"] --> S1_WK["sentinel1_plot_weekly.csv"]
    GEE_S2_RE["GEE S2_SR + CLOUD_PROB 20m"] --> S14["14_disha_s2_rededge_s2cloudless.py"] --> S2_RE["disha_s2_rededge_monthly.csv"]
    GEE_S2_LAI["GEE S2_SR + CLOUD_PROB 10m"] --> S17["17_disha_s2_lai_fixed.py"] --> S2_LAI["disha_s2_lai_monthly.csv"]
    GEE_S2_SC["GEE S2_SR + CLOUD_PROB Scene 10m"] --> S28["28_disha_s2_scene_level.py"] --> S2_SC["disha_s2_scene_level.csv (89,120 rows)"]

    GEE_OLM["GEE OpenLandMap + S1/S2"] --> S11["11_fetch_new_sources.py"]
    S11 --> OLM["openlandmap_soil.csv"] & S1_M["sentinel1_soil_moisture_monthly.csv"]
    S11 -.->|"sentinel2_lai_monthly.csv [MISSING]"| S12["12_ / 16_ [BROKEN/PARTIAL]"]

    %% Thermal Anchor & Alignment (Disha Pipeline)
    ORPHAN_LST["[EXTRACTED-UNDOCUMENTED] landsat_lst_observations.csv (2,294 rows)"] --> S08["08_landsat_thermal_cwsi.py + Open-Meteo IFS/ERA5/NASA"]
    S08 --> TH_ENH["landsat_thermal_enhanced.csv (2,294 x 73)"]
    S08 --> TH_MON["landsat_cwsi_monthly.csv"]
    TH_ENH & S1_WK --> S27["27_disha_sar_features_final.py (supersedes 25_)"] --> S1_AL["disha_s1_thermal_aligned_final.csv"]
    TH_ENH & S2_SC --> S29["29_disha_s2_thermal_aligned.py"] --> S2_AL["disha_s2_thermal_aligned.csv"]
    S1_AL & S2_AL --> S30["30_disha_irrigation_observations.py"] --> OBS["disha_irrigation_observations.csv (2,294 x 51)"]

    OBS & MD --> S32["32_disha_calendar_weather_features.py"] --> CW["disha_calendar_weather_features.csv"]
    OBS & CW --> S33["33_disha_feature_universe.py"] --> FU["disha_feature_universe.csv (2,294 x 98, non-causal)"]

    FU --> BENCH_LEAK["35_-40_, 42_, 43_ (GroupKFold benchmarks on leaking features)"]
    FU & TH_ENH --> S44["44_disha_causal_normalization.py"] --> FUC["disha_feature_universe_causal.csv (2,294 x 108)"]
    FUC --> S50["50_disha_feature_manifest.py"] --> MAN["disha_irrigation_baseline_features.csv (61 causal features) + manifest.json"]

    %% Incremental External Validations
    TH_ENH --> S47["47_disha_chirps_features.py (GEE CHIRPS v2 DAILY)"] --> CH["disha_chirps_features.csv"]
    TH_ENH --> S52["52_disha_smap_features.py (GEE SMAP SPL4SMGP/008)"] --> SM["disha_smap_features.csv"]
    FUC & MAN --> S41["41_"] & S48["48_ (+CHIRPS)"] & S49["49_ (CWSI sens)"] & S53["53_ (+SMAP)"] & S54["54_ (+Temporal History)"]
    S54 -.->|"feeds"| S55["55_disha_temporal_ablation.py [OUTPUT MISSING]"]
```

---

## 3. Exhaustive Audit of All 65 Root Scripts

### Phase 01–04: Geometry, Climate, Soil, Satellite & FAO-56 Digital Twin

| Script | Purpose | Data Source(s) | Inputs | Outputs (`[EXISTS]` / `[MISSING]`) | Dependencies | Indices / Features Calculated | Executed | Dependents | Superseded By |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_clean_boundaries.py` | Normalize polygon geometry/CRS/centroids | Local shapefiles (2018-19) | `data/raw/shapefiles_2018_19/*.shp` `[MISSING]` | `plots_master.gpkg`, `.geojson`, `plots_summary.csv` `[EXISTS]` | `geopandas`, `shapely`, `pandas` | `plot_id`, `village`, `area_ha`, `centroid_lat/lon` | YES (prior) | Almost all scripts (`02*`, `11_`, `14_`, `17_`, `28_`, `47_`, `52_`) | None (upstream raw missing) |
| `02a_fetch_weather_soil.py` | Fetch NASA POWER daily weather & SoilGrids 0-30 cm | NASA POWER REST; ISRIC SoilGrids WCS | `plots_master.gpkg` `[EXISTS]` | `weather_daily.csv`, `soil_properties.csv`, `soil_properties_rest_backup.csv` `[EXISTS]` | `requests`, `rasterio` | 8 weather vars (`T2M`, `PRECTOTCORR`, etc.); 8 thickness-weighted soil props | YES | `02c_` | `32_` (weather), `08_` (IFS/ERA5) |
| `02b_fetch_satellite.py` | Fetch monthly S2 NDVI/NDWI (QA60 mask) | GEE `COPERNICUS/S2_SR_HARMONIZED` | `plots_master.gpkg` `[EXISTS]` | `ndvi_ndwi_monthly.csv` `[EXISTS]` | `earthengine-api` (`ee`), `geopandas` | `ndvi_mean`, `ndwi_mean` (McFeeters), pixel counts | YES | `02c_`, `15_`, `16_`, `22_`, `26_` | `14_`/`28_` (`s2cloudless`) |
| `02c_merge_and_validate.py` | Merge plots + daily weather + static soil + monthly S2 | Local CSV/GPKG | `plots_master.gpkg`, `weather_daily.csv`, `soil_properties.csv`, `ndvi_ndwi_monthly.csv` | `master_daily.csv` `[EXISTS]` (204,560 × 94) | `pandas`, `geopandas` | Panel assembly | YES | `03a_`–`07_`, `09_`, `10_`, `12_`, `26_`, `32_`–`55_` | `30_`/`33_` (for obs-date ML) |
| `02d_fetch_sentinel1.py` | Weekly S1 VV/VH SAR composites + MAD Z-scores | GEE `COPERNICUS/S1_GRD` (DESCENDING only) | `plots_master.gpkg` `[EXISTS]` | `sentinel1_plot_weekly.csv` `[EXISTS]` (23,920 rows) | `ee`, `geopandas`, `pandas` | `vv/vh_mean/median_db`, `vv_vh_ratio_mean/median_db`, post-hoc `robust_z`, `28d_change_db` | YES | `13_`, `16_`, `24_`, `25_`, `27_` | Enhanced by `13_`, `27_`, `44_` |
| `02e_fetch_landsat_optical.py` | Extract same-scene Landsat L8/L9 optical indices | GEE `LANDSAT/LC08/09/C02/T1_L2` | `plots_master.gpkg`, `landsat_lst_observations.csv` `[EXISTS]` | `landsat_optical_observations.csv` `[MISSING]` | `ee`, `geopandas` | `NDVI_LS`, `EVI`, `NDMI_LS`, `NBR_LS`, `NDWI_LS`, SR B2–B7 | NO | None | Partially `28_`/`29_` (S2) |
| `02f_extract_terrain.py` | Extract plot elevation, slope, sin/cos aspect | GEE `COPERNICUS/DEM/GLO30_2024_1` | `plots_master.gpkg` `[EXISTS]` | `terrain_plot_features.csv` `[MISSING]` | `ee`, `geopandas` | `elevation_mean/median_m`, `slope_mean/median_deg`, `aspect_sin/cos` | NO | None | None (static terrain unextracted) |
| `03a_compute_eto.py` | Compute FAO-56 Penman-Monteith daily `eto_mm` | Local `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `master_daily.csv` (in-place) `[EXISTS]` | `numpy`, `pandas` | `eto_mm` (`ALBEDO=0.23`, `T`, `RH2M`, `WS2M`, `PS`, `Rs`) | YES | `03b_`, `32_` | None |
| `03b_compute_kc_etc.py` | Interpolate NDVI & compute NDVI-scaled `kc`, `etc_mm` | Local `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `master_daily.csv` (in-place) `[EXISTS]` | `pandas` | `ndvi_filled`, `kc` (0.40–1.25 linear P5–P95), `etc_mm` | YES | `03d_`, `04a_` | None |
| `03c_soil_hydraulic_params.py` | Saxton-Rawls (2006) `theta_fc` & `theta_wp` | Local `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `master_daily.csv` (in-place) `[EXISTS]` | `numpy`, `pandas` | `theta_wp`, `theta_fc` | YES | `03d_` | `11_` OpenLandMap tested |
| `03d_water_balance.py` | Daily FAO-56 root-zone depletion digital twin | Local `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `master_daily.csv` (in-place) `[EXISTS]` | `numpy`, `pandas` | `root_depth_m`, `taw_mm`, `raw_mm`, `depletion_mm`, `irrigation_net_mm`, `irrigation_gross_mm` | YES | `03e_`, `04a_`, `09_`, `10_`, `12_`, `26_`, `35_`–`55_` | None (provides ML target!) |
| `03e_plot_sanity_check.py` | Diagnostic 3-panel plot of annual water balance | Local `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `sanity_check_bisnal_001_2023.png` `[EXISTS]` | `matplotlib`, `pandas` | Visualization only (missing `matplotlib` in `.venv`) | PARTIAL (1 plot) | None | None |
| `04a_build_ml_dataset.py` | Next-day depletion table (`cv_fold=village`, perfect foresight) | Local `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `ml_dataset.csv` `[MISSING]` | `numpy`, `pandas` | `depletion_today`, `*_next`, `doy_sin/cos_next` | NO | None | `33_`–`55_` |

### Phase 05–12: Weekly Phenology, Crop Cycles, GDD, Growth Stage, Thermal CWSI & Health Scores

| Script | Purpose | Data Source(s) | Inputs | Outputs (`[EXISTS]` / `[MISSING]`) | Dependencies | Indices / Features Calculated | Executed | Dependents | Superseded By |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `05_fetch_weather_forecast.py` | Pull 16-day Open-Meteo `et0` + precip forecast | Open-Meteo Forecast API | `plots_master.gpkg` `[EXISTS]` | `weather_forecast.csv` `[MISSING]` | `requests`, `geopandas` | `eto_mm`, `rain_mm_forecast` | NO | Planned advisory feed | None |
| `05a_fetch_weekly_phenology.py` | 7-day S2 NDVI/NDWI composites for cycle tracking | GEE `S2_SR_HARMONIZED` + `S2_CLOUD_PROBABILITY < 40` | `plots_master.gpkg` `[EXISTS]` | `ndvi_ndwi_weekly_phenology.csv` `[EXISTS]` (29,280 rows) | `ee`, `geopandas` | Weekly `ndvi_mean`, `ndwi_mean`, `source_image_count` | YES | `05b_`, `13_` | Scene-level `28_` (for modeling) |
| `05b_reconstruct_crop_cycles.py` | Sequential cycle onset & harvest detection (`v4`) | Weekly NDVI time series | `ndvi_ndwi_weekly_phenology.csv` `[EXISTS]` | `crop_cycles_inferred_v4.csv` `[EXISTS]` (322 cycles) | `numpy`, `pandas` | `cycle_onset_date` ± bounds, `cycle_onset_type`, `harvest_date_estimated` | YES | `05c_` | Supersedes `v1`–`v3` (`planting_dates_inferred.csv`) |
| `05c_qc_crop_cycles.py` | Evidence-based QC flags for cycles | `05b` cycles | `crop_cycles_inferred_v4.csv` `[EXISTS]` | `crop_cycles_qc.csv` (322), `crop_cycles_gdd_ready.csv` (312) `[EXISTS]` | `numpy`, `pandas` | `qc_status`, `cycle_use_for_gdd`, `planting_date_estimated` | YES | `06_` | None |
| `06_compute_gdd.py` | Bounded cycle-aware GDD (`Tbase=10°C`, cap 720d) | `master_daily.csv` + cycles | `master_daily.csv`, `crop_cycles_gdd_ready.csv` `[EXISTS]` | `master_daily.csv` (in-place) `[EXISTS]` | `numpy`, `pandas` | `gdd_daily`, `gdd_accumulated`, `days_since_cycle_onset`, `gdd_cycle_progress` | YES | `07_`, `34_` | None (`34_` fixes join loss) |
| `07_growth_stage_model.py` | Rule-based sugarcane stage + GDD/NDVI corroboration | `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `master_daily.csv` (in-place) `[EXISTS]` | `numpy`, `pandas` | `growth_stage` (`<36d` Germ, `<101d` Till, `<271d` Grand, `≥271d` Mat), `ndvi_30d_change` | YES | `09_`, `10_`, `30_`–`55_` | Needs field calibration |
| `08_landsat_thermal_cwsi.py` | Enrich Landsat LST with IFS/ERA5/NASA weather & CWSI v3 | Open-Meteo Archive (`ifs`/ERA5) + NASA POWER + local LST | `landsat_lst_observations.csv`, `master_daily.csv`, `plots_master.gpkg` | `landsat_thermal_enhanced.csv` (2,294×73), `landsat_cwsi_monthly.csv`, `master_daily.csv`, caches `[EXISTS]` | `requests`, `numpy`, `pandas` | `cwsi_relative` (VPD P10/P90 quantile envelope), `thermal_stress_percentile`, `delta_t_c`, `ifs_vpd_kpa` | YES | `13_`, `25_`, `27_`, `29_`, `32_`–`54_` | `44_` fixes non-causal leakage |
| `09_growth_predictions_export.py` | Export latest per-plot snapshot for UI card | `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `growth_predictions_80plots.csv` `[MISSING]` | `pandas` | Latest stage, GDD, depletion snapshot | NO | App feed | None |
| `10_growth_health_score.py` | Composite VHI + CWSI + Depletion score (0–100) | `master_daily.csv` | `master_daily.csv` `[EXISTS]` | `growth_health_scores.csv` `[MISSING]` | `pandas` | `vci`, `tci`, `growth_health_score` (`0.35*VCI+0.25*TCI+0.20*CWSIc+0.20*Depc`) | NO | App feed | `12_` (extends with LAI/SMCI) |
| `11_fetch_new_sources.py` | Fetch static OpenLandMap soil, S1 monthly VV, S2 LAI | GEE (`OpenLandMap`, `S1_GRD`, `S2_SR`) | `plots_master.gpkg` `[EXISTS]` | `openlandmap_soil.csv`, `sentinel1_soil_moisture_monthly.csv` `[EXISTS]`; `sentinel2_lai_monthly.csv` `[MISSING]` | `ee`, `geopandas` | `olm_*`, `vv_backscatter_db`, EVI-based `LAI` (failed output) | PARTIAL (2/3) | `12_`, `16_`, `24_` | `02d_` (S1), `17_`/`28_` (LAI) |
| `12_crop_growth_index_final.py` | 6-factor composite index (`VCI+TCI+LCI+SMCI+CWSI+Dep`) | Local CSVs | `master_daily.csv`, `openlandmap_soil.csv`, `sentinel1_soil_moisture_monthly.csv`, `sentinel2_lai_monthly.csv` `[MISSING]` | `crop_growth_index_80plots.csv` `[MISSING]` | `pandas` | `lci`, `smci`, `crop_growth_index` (`0.25/0.20/0.15/0.15/0.15/0.10`) | NO | App feed | Uncalibrated heuristic |

### Disha Phase (13–55 + Utilities): Multi-Sensor Alignment, Leakage Audits, External Checks & Benchmarks

| Script | Purpose | Data Source(s) / Inputs | Outputs (`[EXISTS]` / `[MISSING]`) | Dependencies | Key Features / Findings | Executed | Dependents | Superseded By |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `13_disha_phase1_derived_features.py` | Historical robust-Z, S1 28d changes, high-stress flags | `sentinel1_plot_weekly.csv`, `ndvi_ndwi_weekly_phenology.csv`, `landsat_thermal_enhanced.csv`, `plots_summary.csv` | `disha_sentinel1_weekly_enhanced.csv`, `disha_weekly_spectral_anomalies.csv`, `disha_thermal_anomalies.csv`, `disha_thermal_coverage_audit.csv` `[EXISTS]` | `numpy`, `pandas` | `*_robust_z`, `sar_moisture_change_score`, `thermal_high_stress_relative_flag` | YES | `44_` (reads `disha_sentinel1_weekly_enhanced.csv`) | `44_` (causal versions) |
| `14_disha_s2_rededge_s2cloudless.py` | Monthly 20 m S2 Red-Edge + `s2cloudless` (<45%) | GEE `S2_SR_HARMONIZED` + `S2_CLOUD_PROBABILITY` | `disha_s2_rededge_monthly.csv` `[EXISTS]` (6,243 rows) | `ee`, `geopandas` | `ndvi_s2cloudless`, `ndwi_s2cloudless`, `ndre_b5/6/7` (`B8A`), raw RE bands | YES | `15_`, `16_`, `22_`, `26_` | `28_` (scene-level) |
| `15_compare_s2_products.py` | QA60 (`02b`) vs `s2cloudless` (`14_`) correlation & monsoon check | `ndvi_ndwi_monthly.csv`, `disha_s2_rededge_monthly.csv` | `disha_s2_quality_comparison.csv`, `_summary.csv`, `disha_s2_monsoon_comparison.csv` `[EXISTS]` | `pandas`, `numpy` | Monsoon coverage & correlation benchmark | YES | QC report | None |
| `16_disha_step3_qc.py` | QC audit of `11_` + `14_` outputs (expects `11_` LAI file) | `openlandmap_soil.csv`, `s1_monthly/weekly`, `s2`, `s2_rededge`, `soil_properties.csv`, `sentinel2_lai_monthly.csv` `[MISSING]` | `disha_step3_dataset_audit.csv`, `_openlandmap_qc.csv`, `_lai_qc.csv`, `_rededge_qc.csv`, correlations `[EXISTS]` | `pandas` | Missingness & correlation tables | PARTIAL | None | `22_`, `24_` |
| `17_disha_s2_lai_fixed.py` | Fixed 10 m S2 `s2cloudless` (<40%) monthly EVI & Boegh LAI | GEE `S2_SR` + `S2_CLOUD_PROBABILITY` | `disha_s2_lai_monthly.csv` `[EXISTS]` (6,720 rows) | `ee`, `geopandas` | `LAI = max(0, 3.618*EVI - 0.118)` | YES | `22_`, `26_`, `disha_proxy_feature_test` | `28_` (scene-level) |
| `22_disha_lai_qc.py` | LAI monthly/plot coverage & Pearson/Spearman vs NDVI/NDRE | `disha_s2_lai_monthly.csv`, `ndvi_ndwi_monthly.csv`, `disha_s2_rededge_monthly.csv` | `disha_lai_monthly_qc.csv`, `_plot_coverage.csv`, `_ndre_correlations.csv` `[EXISTS]` | `pandas` | Coverage & redundancy QC | YES | Reporting | None |
| `24_disha_s1_redundancy.py` | Compare `11_` monthly VV vs `02d_` weekly VV/VH | `sentinel1_soil_moisture_monthly.csv`, `sentinel1_plot_weekly.csv` | `disha_s1_redundancy.csv`, `_summary.csv`, `_monthly.csv` `[EXISTS]` | `pandas` | Quantifies weekly vs monthly agreement | YES | Reporting | None |
| `25_disha_s1_thermal_aligned.py` | Align S1 weekly SAR backwards to each Landsat thermal date | `landsat_thermal_enhanced.csv`, `sentinel1_plot_weekly.csv` | `disha_s1_thermal_aligned.csv` `[EXISTS]` | `numpy`, `pandas` | `sar_vv_recent`, `sar_vv_robust_z`, gaps | YES | `26_` | **`27_`** (fixes true 7d/28d lags) |
| `26_disha_feature_ablation_v2.py` | GroupKFold ExtraTrees ablation adding LAI & NDRE | `25_` output, `02b_`, `17_`, `14_`, `master_daily.csv` | `disha_feature_ablation_v3.csv` `[EXISTS]` | `scikit-learn` (`ExtraTreesRegressor`) | Ablation of LAI & NDRE vs `depletion_mm` | YES | Modeling decisions | `35_`–`54_` |
| `27_disha_sar_features_final.py` | Align S1 recent + true backward `lag7` (`≤14d`) & `lag28` (`≤14d`) changes | `landsat_thermal_enhanced.csv`, `sentinel1_plot_weekly.csv` | `disha_s1_thermal_aligned_final.csv` `[EXISTS]` (2,294×97) | `numpy`, `pandas` | `sar_*_change_7d_actual`, `sar_*_change_28d_actual`, `sar_vv_robust_z` | YES | `30_` | `44_` fixes `sar_vv_robust_z` |
| `28_disha_s2_scene_level.py` | Per-scene 10 m S2 optical + RE + EVI + Boegh LAI + cloud prob | GEE `S2_SR_HARMONIZED` + `S2_CLOUD_PROBABILITY` | `disha_s2_scene_level.csv` `[EXISTS]` (89,120×20) | `ee`, `geopandas` | Scene-level `ndvi`, `ndwi`, `ndre_b5/6/7` (`B8`!), `evi`, `lai`, `cloud_probability_mean` | YES | `29_` | None (core S2 scene store) |
| `29_disha_s2_thermal_aligned.py` | Select best valid S2 scene in prior 30 days before each thermal date | `landsat_thermal_enhanced.csv`, `disha_s2_scene_level.csv` | `disha_s2_thermal_aligned.csv` `[EXISTS]` (2,294×18) | `numpy`, `pandas` | `s2_ndvi`, `s2_ndwi`, `s2_ndre_b5/6/7`, `s2_evi`, `s2_lai`, `s2_days_before_thermal` | YES | `30_` | None |
| `30_disha_irrigation_observations.py` | Combine thermal + aligned S1 (`27_`) + aligned S2 (`29_`) | `disha_s1_thermal_aligned_final.csv`, `disha_s2_thermal_aligned.csv` | `disha_irrigation_observations.csv` `[EXISTS]` (2,294×51) | `pandas` | Unified multi-sensor observation table (`51` cols) | YES | `31_`, `32_`, `33_` | None |
| `31_disha_temporal_irrigation_features.py` | Build observation-lag features & rolling 3-obs means | `disha_irrigation_observations.csv` | `disha_irrigation_temporal_features.csv` `[MISSING]` | `numpy`, `pandas` | `*_change_previous`, `*_previous_3`, `precip_minus_et0_previous_3` | NO | None | **`54_`** (causal history) |
| `32_disha_calendar_weather_features.py` | Strictly prior `3d/7d/14d/30d` rolling weather (Tetens VPD, rain, ET0, heat) | `disha_irrigation_observations.csv`, `master_daily.csv` | `disha_calendar_weather_features.csv` `[EXISTS]` (2,294×45) | `numpy`, `pandas` | `precip_sum/days_*d`, `et0_sum_*d`, `vpd_mean/max/high_days_*d`, `heat_days_*d`, `precip_minus_et0_*d`, `consecutive_dry_days_daily` | YES | `33_` | None |
| `33_disha_feature_universe.py` | Merge `30_` + `32_` into 98-col ML universe (non-causal CWSI/SAR) | `disha_irrigation_observations.csv`, `disha_calendar_weather_features.csv` | `disha_feature_universe.csv` (2,294×98), `_qc.csv` `[EXISTS]` | `pandas` | 65 modeled candidate features + QC flags | YES | `34_`–`44_`, `disha_gdd_qc` | `44_` (causal table) |
| `34_disha_gdd_recovery.py` | Recover plot-day `gdd_accumulated` onto thermal dates from `master_daily.csv` | `disha_feature_universe.csv`, `master_daily.csv` | `disha_gdd_recovered.csv` `[EXISTS]` (2,294×24) | `numpy`, `pandas` | `gdd_recovered`, `gdd_recovery_status`, `cycle_use_for_gdd` | YES | Audit (`GDD` diagnostics) | None |
| `35_disha_full_feature_benchmark.py` | GroupKFold model shootout (`ExtraTrees`, `RF`, `Ridge`, `HistGBR`, `GBR`) | `disha_feature_universe.csv`, `master_daily.csv` | `disha_full_feature_benchmark.csv`, `_predictions.csv` `[EXISTS]` | `scikit-learn` | 28-row multi-model × feature-group comparison | YES | `36_` | `41_` / `44_` (causal/time) |
| `36_disha_rf_optimization.py` | GroupKFold RF grid tuning & permutation importance (62 feats) | `disha_feature_universe.csv`, `master_daily.csv` | `disha_rf_optimization.csv`, `disha_rf_permutation_importance.csv` `[EXISTS]` | `scikit-learn` | Permutation importance across 62 features | YES | `37_` | `44_` |
| `37_disha_nested_rf_validation.py` | Nested GroupKFold (5×5) RF evaluation | `disha_feature_universe.csv`, `master_daily.csv` | `disha_nested_rf_results.csv`, `_folds.csv` `[EXISTS]` | `scikit-learn` | Unbiased spatial CV depletion RMSE | YES | `38_` | `44_` |
| `38_disha_rf_regularization.py` | Regularized RF hyperparameter sweep in nested GroupKFold | `disha_feature_universe.csv`, `master_daily.csv` | `disha_rf_regularization_folds.csv`, `_predictions.csv`, `_configs.csv` `[EXISTS]` | `scikit-learn` | Overfitting gap vs regularization grid | YES | `39_` | `44_` |
| `39_disha_irrigation_decision_validation.py` | Binary P75 depletion alert validation (`precision/recall/F1/ROC/PR-AUC`) | `disha_feature_universe.csv`, `master_daily.csv` | `disha_irrigation_decision_folds.csv`, `_predictions.csv` `[EXISTS]` | `scikit-learn` | Decision-level threshold metrics under GroupKFold | YES | `40_` | `41_` / `49_` |
| `40_disha_irrigation_threshold_analysis.py` | Sweep depletion quantiles for alert decision trade-offs | `disha_irrigation_decision_predictions.csv` | `disha_irrigation_threshold_analysis.csv` `[EXISTS]` | `scikit-learn` | Quantile precision/recall curve | YES | Reporting | None |
| `41_disha_time_aware_validation.py` | **Expanding-window forward-year validation (2022–2025)** on causal features | `disha_feature_universe_causal.csv`, `master_daily.csv` | `disha_time_aware_folds.csv`, `_predictions.csv` `[EXISTS]` | `scikit-learn` | Realistic future-year depletion RMSE & classification | YES | `48_`, `49_`, `50_` | None (core temporal protocol) |
| `42_disha_temporal_drift_audit.py` | Year-by-year covariate & feature-target correlation drift audit | `disha_feature_universe.csv`, `master_daily.csv` | `disha_temporal_drift_features.csv`, `_target.csv` `[EXISTS]` | `pandas`, `numpy` | Identifies unstable multi-year features | YES | Feature selection | None |
| `43_disha_full65_nested_benchmark.py` | Nested GroupKFold comparison of 62 vs 65 features (adding GDD) | `disha_feature_universe.csv`, `master_daily.csv` | `disha_full65_nested_benchmark.csv`, `_folds.csv` `[EXISTS]` | `scikit-learn` | Tests `state_gdd_accumulated`, etc. in spatial CV | YES | Auditing | Needs causal re-run |
| `44_disha_causal_normalization.py` | **Recompute causal `t < t_obs` VPD-CWSI, thermal pctl, & S1 Z-score** | `disha_feature_universe.csv`, `landsat_thermal_enhanced.csv`, `disha_sentinel1_weekly_enhanced.csv` | `disha_feature_universe_causal.csv` (2,294×108), `_causal_normalization_audit.csv` `[EXISTS]` | `numpy`, `pandas` | Strictly past-only `cwsi_relative`, `thermal_stress_percentile`, `sar_vv_robust_z` | YES | `41_`, `48_`, `49_`, `50_`, `53_`, `54_`, `55_` | **Canonical feature table** |
| `46_disha_target_dependency_audit.py` | Empty placeholder script (0 bytes) | — | None | — | Empty file | NO | None | — |
| `47_disha_chirps_features.py` | Extract prior `3/7/14/30d` CHIRPS v2 rainfall (`UCSB-CHG/CHIRPS/DAILY`, 5 km) | GEE `CHIRPS/DAILY`; `plots_master.geojson`, `landsat_thermal_enhanced.csv` | `disha_chirps_features.csv` `[EXISTS]` (2,294×18) | `ee`, `pandas` | `chirps_precip_sum/days_*d`, `chirps_days_since_rain`, `chirps_consecutive_dry_days` | YES | `48_` | Upgrade candidate -> CHIRPS v3 |
| `47b_disha_chirps_single_test.py` | Single-scene CHIRPS debug sanity script | GEE `UCSB-CHG/CHIRPS/DAILY`; `plots_master.geojson` | Stdout only | `ee` | Test helper | YES | None | Obsolete debug test |
| `47c_disha_chirps_pixel_test.py` | Single-pixel CHIRPS debug test | GEE `UCSB-CHG/CHIRPS/DAILY`; `plots_master.geojson` | Stdout only | `ee` | Test helper | YES | None | Obsolete debug test |
| `48_disha_chirps_incremental_validation.py` | Forward-year test adding CHIRPS v2 to 62 causal baseline | `disha_feature_universe_causal.csv`, `disha_chirps_features.csv`, `master_daily.csv` | `disha_chirps_incremental_{folds,summary,predictions}.csv` `[EXISTS]` | `scikit-learn` | Concluded negligible gain over ERA5/NASA baseline | YES | `50_` manifest | None |
| `49_disha_causal_baseline_sensitivity.py` | Forward-year ablation testing `cwsi_relative` & causal normalization | `disha_feature_universe_causal.csv`, `master_daily.csv` | `disha_causal_baseline_sensitivity_*.csv` `[EXISTS]` | `scikit-learn` | Showed excluding `cwsi_relative` stabilized/improved baseline -> **61 frozen features** | YES | `50_` | None |
| `50_disha_feature_manifest.py` | **Freeze 61 causal baseline features & experiment benchmarks** | `disha_feature_universe_causal.csv` | `disha_irrigation_baseline_features.csv` (62 rows), `disha_irrigation_experiment_manifest.json` `[EXISTS]` | `pandas`, `json` | Canonical 61-feature manifest (`optical` 7, `thermal` 7, `sar` 9, `weather_*` 38) | YES | `53_`, `54_`, `55_` | None (active freeze) |
| `51a_disha_smap_single_test.py` | Single-timestamp SMAP L4 GEE test | GEE `NASA/SMAP/SPL4SMGP/008`; `plots_master.geojson` | Stdout only | `ee` | Test helper | YES | None | Obsolete debug test |
| `52_disha_smap_features.py` | Extract thermal-aligned SMAP L4 (9 km, `0-5cm` & `0-100cm`) SM/wetness | GEE `NASA/SMAP/SPL4SMGP/008`; `plots_master.geojson`, `landsat_thermal_enhanced.csv` | `disha_smap_features.csv` `[EXISTS]` (2,294×25) | `ee`, `pandas` | `smap_surface/rootzone_sm_latest`, wetness, percentiles, 1d/3d/7d deltas | YES | `53_` | Regional check (too coarse for plots) |
| `53_disha_smap_incremental_validation.py` | Forward-year ablation adding SMAP L4 to frozen 61-feature baseline | `disha_feature_universe_causal.csv`, `disha_irrigation_baseline_features.csv`, `disha_smap_features.csv`, `master_daily.csv` | `disha_smap_incremental_{folds,summary,predictions}.csv` `[EXISTS]` | `scikit-learn` | Incremental SMAP evaluation | YES | Manifest tracking | None |
| `54_disha_temporal_history_features.py` | Engineer causal prior-obs deltas & rates (NDVI, LAI, EVI, NDRE, LST, stress) & validate | `disha_feature_universe_causal.csv`, `disha_irrigation_baseline_features.csv`, `master_daily.csv` | `disha_temporal_history_{features,folds,summary,predictions}.csv` `[EXISTS]` | `scikit-learn` | `*_change_previous`, `*_change_per_day`, `days_since_previous_observation` | YES | `55_` | Supersedes `31_` |
| `55_disha_temporal_ablation.py` | Forward-year ablation of individual temporal history features | `disha_feature_universe_causal.csv`, `50_` manifest, `54_` features, `master_daily.csv` | `disha_temporal_ablation_{folds,summary,predictions}.csv` `[MISSING]` | `scikit-learn` | Temporal feature selection | NO | None | None |
| `disha_gdd_qc.py` | Inspect yearly/stage missingness of `state_gdd_accumulated` | `disha_feature_universe.csv` | `disha_gdd_qc.csv` `[EXISTS]` | `pandas` | Identified GDD missingness leading to `34_` | YES | `34_` | None |
| `disha_proxy_feature_test.py` | Early GroupKFold proxy ablation on aligned S1+S2 LAI+NDRE | `master_daily.csv`, `sentinel1_soil_moisture_monthly.csv`, `disha_s2_lai_monthly.csv`, `disha_s2_rededge_monthly.csv` | `disha_proxy_feature_test_v2.csv` (2 B empty!), `disha_proxy_feature_importance_v2.csv` `[MISSING]` | `scikit-learn` | Superseded prototype benchmark | BROKEN/OLD | None | `26_` & `35_`–`43_` |

---

## 4. Parallel Disconnected Subproject Pipelines

| Component | Status | Pipeline / Purpose | Key Files | Relationship to Root Research Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **`WeatherStation/`** | `[AVAILABLE-NOT-INTEGRATED]` | Active ESP32 local weather polling + Logitech BRIO 4K DirectShow image capture -> local SQLite `smartcane.db` -> Google Apps Script Sheets & Drive OAuth sync. Latest logs/captures Sept 2026. | [`main.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/main.py), [`weather_service.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/weather_service.py), [`camera_manager.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/camera_manager.py), [`google_sync.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/google_sync.py), [`database.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/database.py) | Hardware telemetry logs exist locally (`smartcane.db`, 61 KB) and on Google Sheets, **NOT ingested** into root calibration or weather validation. |
| **`SmartCane_Camera/`** | `[AVAILABLE-NOT-INTEGRATED]` | Earlier Sept 2026 Logitech BRIO prototype with unit tests (`test_camera_manager.py`, etc.) and empty `src/main.py`. | [`src/capture_service.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane_Camera/src/capture_service.py), [`src/light_checker.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane_Camera/src/light_checker.py) | Precursor to `WeatherStation/`. Unit test suite not ported to `WeatherStation/`. |
| **`SmartCane/`** | `[AVAILABLE-NOT-INTEGRATED]` | Kotlin/Compose prototype + Flutter UI + FastAPI backend serving 5 Decision Tree `.joblib` models trained on 252k synthetic rows (`v4_sample_252k_rows.csv.gz`). Bundles copies of `Farm_CC_Mapping.csv` & `KIAAR_Cleaned_Farm_Boundaries.geojson`. | [`backend/main.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/backend/main.py), [`backend/ml_inference.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/backend/ml_inference.py), [`backend/ml/model_registry.json`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/backend/ml/model_registry.json) | Shares plot registry metadata only; `.joblib` models are **not** connected to the GEE/FAO-56 causal root research (`35_`–`55_`) and contain a `scikit-learn` version mismatch (`1.8.0` artifact vs `1.5.0` pinned). |
| **`Smart-Cane-Backend-/`** | `[AVAILABLE-NOT-INTEGRATED]` | Standalone Jan 2023 synthetic IoT node (`NODE_SC_01`) prototype using NASA POWER hourly + ISRIC REST + Kaggle crop reference + heuristic rule engine. | [`feature_engineering/*.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/Smart-Cane-Backend-/feature_engineering/feature_pipeline.py), [`decision_engine/*.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/Smart-Cane-Backend-/decision_engine/decision_pipeline.py) | Implements simplified custom `feat_irrigation_demand_index` and Hargreaves-like `feat_et0` on synthetic stream; isolated from real KIAAR polygons. |
