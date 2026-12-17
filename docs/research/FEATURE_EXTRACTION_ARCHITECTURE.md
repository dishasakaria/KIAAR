# Research-Grade Unified Feature Extraction Architecture

**Objective:** Design a modular, leakage-free, provenance-complete extraction pipeline covering all 79–80 KIAAR sugarcane plots across Bisnal, Kesarkoppa, and Nagaral (and ready to scale to new farms) without downloading redundant satellite image archives or introducing artificial resampling artifacts.  
**Design Status:** **`[PROPOSED-EXTRACTION]`** & **`[PROPOSED-RESEARCH]`** blueprint building directly on lessons from [`01_`–`55_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/EXISTING_FEATURE_AUDIT.md).

---

## 1. Architectural Principles & Non-Negotiable Scientific Invariants

1. **No Silent Interpolation of Missing Observations:** Clouded Sentinel-2, Landsat, or ECOSTRESS dates remain explicit missing values (`NaN`) with exact staleness timestamps (`days_since_last_valid_obs`) and missingness reason codes (`CLOUD_MASKED`, `SHADOW`, `NO_OVERPASS`, `BELOW_MIN_PIXEL_FRACTION`). Model-ready lag alignment (`last-observation-carried-forward` or exponential age decay) happens only in a separate, explicitly documented modeling dataset step—never inside raw extracted feature tables.
2. **Respect Native Spatial Resolution (Zero Fake Downscaling):**
   - Never resample `100 m` Landsat TIR, `250 m` SoilGrids/MODIS, `5.5 km` CHIRPS v3, `9 km` ERA5-Land, or `9 km` SMAP L4 to `10 m` and treat them as plot-differentiating predictors.
   - Assign an explicit `spatial_support_tier` (`PLOT_10M`, `PLOT_20M`, `PLOT_MIXED_30M_70M`, `COARSE_100M_TIR`, `VILLAGE_5KM_11KM`, `REGIONAL_250M_55KM`) to every column so cross-plot models cannot mistake village weather variance for plot-level crop behavior.
3. **Strict Causal Normalization Only:** Historical baselines, Z-scores, percentiles, OPTRAM wet/dry edges, and CWSI VPD envelopes (`08_`/`44_`) **must** be computed strictly over observations prior to target timestamp $t$ ($t' < t$). Full-period dataset statistics (`08_`, `13_`, `25_`, `27_`, `35_`–`43_`) are prohibited in model pipelines.
4. **Physical Domain Aggregation Order:** For Sentinel-1 SAR, convert `dB -> linear sigma0 = 10^(dB/10)` **before** spatial reducer averaging (`ee.Reducer.mean()/median()`) and **before** computing ratios (`CR`, `RVI4S1`), separating `ASCENDING` and `DESCENDING` relative orbits so look-angle geometry is never mixed. Similarly, keep Sentinel-2 10 m VNIR (`B2,B3,B4,B8`) and 20 m Red-Edge/SWIR (`B5,B6,B7,B8A,B11,B12`) reductions aware of their native pixel counts (`14_` used 20 m consistently vs `28_` mixing `B8` 10 m with `B5–B7` 20 m).
5. **Cloud Storage & Server-Side Reduction Over Massive Local Archives:**  
   Downloading 7+ years (`2019–2026+`) of raw Sentinel-2, Sentinel-1, Landsat 8/9, HLS, CHIRPS, and ERA5-Land GeoTIFF tiles locally would require hundreds of GB to >1 TB of storage on laptop/OneDrive disks for just ~41.13 ha (`0.41 km²`) of farmland!  
   - **Adopted Policy:** Keep petabyte-scale EO rasters inside **GEE / NASA AppEEARS / CDSE / ASF Cloud** and run server-side polygon reductions + QA stats exporting lightweight **Parquet/CSV plot-time-series tables (~50–150 MB total)** locally.  
   - **Targeted Exception for Local GeoTIFF Chips:** Download compact bounding-box subsets (`~16.35–16.41°N, 75.04–75.18°E` -> a few MB per date) ONLY when server-side APIs do not support required computations (e.g., **ISRO Bhoonidhi EOS-04 / Resourcesat-2 LISS-4**, **NASA-ISRO NISAR L2 GCOV HDF5**, **Sentinel-1 SLC complex C2 `DpRVI`** via CDSE/ASF + `SNAP`/`pyroSAR`), storing raw chips outside Git under DVC/object storage and discarding temporary rasters once plot-level summary metrics + chip QA thumbnails are verified.

---

## 2. Boundary & Geometry Remediation Prerequisite (Step P0)

Before re-extracting any multi-year satellite history, KIAAR must sign off on **one canonical polygon registry** resolving documented discrepancies:
1. Resolve the duplicate **`BE8`** assignment in [`plots_master.gpkg`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/data/processed/plots_master.gpkg) (`bisnal_008` `0.0877 ha` + `bisnal_009` `0.3279 ha`), the **`7_Bisnal_farm_18_19_NEW`** vs **`RECOVERED`** collision, and the **`NH4`** duplicate ID in [`KIAAR_Cleaned_Farm_Boundaries.geojson`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/KIAAR_Cleaned_Farm_Boundaries/KIAAR_Cleaned_Farm_Boundaries.geojson) against [`Farm_CC_Mapping.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/app/src/main/assets/Farm_CC_Mapping.csv) (`79` vs `80` plots).
2. Store **two geometry layers** per plot in `data/canonical/kiaar_plots_v2.gpkg`:
   - `geom_full`: exact surveyed farm boundary in `EPSG:32643` (UTM 43N) and `EPSG:4326`.
   - `geom_interior`: inward buffer (`-5 m` or `-10 m` fallback only where interior area $\ge 0.04\,\text{ha}$) to diagnose boundary contamination from farm roads, bunds, irrigation canals, and neighboring fallow plots on tiny `<0.25 ha` farms.
3. Explicitly map every spatial join via immutable UUID / canonical `cc_number` + `plot_id`.

---

## 3. Unified Extraction Pipeline Architecture

Rather than ad-hoc numbered scripts (`01_`–`55_`) overwriting CSVs in place (e.g., `master_daily.csv` modified by 5 scripts), the new pipeline separates **immutable raw tables**, **sensor-native plot extractions**, **causal feature synthesis**, and **analysis-ready modeling tables**:

```mermaid
flowchart LR
    P0["Stage 0: Canonical Plots\nkiaar_plots_v2.gpkg (full + interior)"]
    S1["Stage 1: Native Sensor Extractors\n(GEE / AppEEARS / Open-Meteo / WeatherStation / Bhoonidhi / ASF)"]
    S2["Stage 2: Normalized Native Observation Stores\n(Parquet partitioned by sensor & year, NO interpolation)"]
    S3["Stage 3: Causal Derived Indices & Anomalies\n(Strictly t' < t: OPTRAM, TVDI, RVI4S1, STSRPI, MRBT-WSI)"]
    S4["Stage 4: Multi-Modal Causal Alignment & Feature Matrix\n(Obs-anchored & daily grid with explicit staleness/QA/support tags)"]
    S5["Stage 5: Model Validation & Advisory Outputs\n(Plotted Stage + CSA-ISI Irrigation Action + Uncertainty)"]

    P0 --> S1 --> S2 --> S3 --> S4 --> S5
```

### Stage-by-Stage Inventory & Status

| Stage | Module / Task | Source(s) | Output Table | Current Status |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | Canonical geometry & registry lock | Surveyed boundaries + `Farm_CC_Mapping.csv` | `data/canonical/plots_v2.gpkg` | **`[PROPOSED-EXTRACTION]`** (replaces ad-hoc `plots_master.gpkg`) |
| **Stage 1A** | **Optical & Red-Edge / SWIR Scenes** (10 m & 20 m native!) | GEE `COPERNICUS/S2_SR_HARMONIZED` + `S2_CLOUD_PROBABILITY` (+ `SCL` shadow mask) | `data/extracted/s2_scenes_v2.parquet` | Upgrade from `[IMPLEMENTED]` (`28_`): add `B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12`, view/sun zenith angles, **NDVI, EVI, SAVI, MSAVI2, NIRv, kNDVI, WDRVI, NDRE(B8A!), IRECI, S2REP, MTCI, CI\_green, NDMI, NMDI, GVMI, MSI, NBR2, BSI, PSRI, SIPI, OPTRAM\_STR**; record 10 m vs 20 m pixel counts separately |
| **Stage 1B** | **Same-Scene Landsat Optical + Thermal** | GEE `LANDSAT/LC08/09/C02/T1_L2` | `data/extracted/landsat_scenes_v2.parquet` | Merge missing producer of `landsat_lst_observations.csv` + **`[AVAILABLE-NOT-INTEGRATED]`** [`02e_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/02e_fetch_landsat_optical.py): extract `ST_B10`, `ST_QA`, `ST_CDIST`, `SR_B2..B7`, `NDVI_LS`, `MSAVI2_LS`, `NDMI_LS`, `NBR2_LS` simultaneously |
| **Stage 1C** | **High-Res Thermal & ET** (Midday stress) | NASA AppEEARS (`ECO2LSTE v002` + `ECO4ESIPTJPL` 70 m) | `data/extracted/ecostress_obs.parquet` | **`[PROPOSED-EXTRACTION]`**: filter solar daytime + high QC flags for peak afternoon stress |
| **Stage 1D** | **Sentinel-1 Linear SAR** (Orbit-split) | GEE `COPERNICUS/S1_GRD` + optional CDSE/ASF SLC (`DpRVI`) | `data/extracted/s1_passes_v2.parquet` | Upgrade from `[IMPLEMENTED]` (`02d_`): convert `dB -> linear` prior to spatial median/mean; keep exact scene acquisition date (not forced weekly median) + relative orbit + incidence angle; compute `RVI4S1`, linear `CR`, `PRVI`, GLCM (`>=0.35 ha`), verify ASC vs DESC |
| **Stage 1E** | **HLS + NISAR + ISRO Bhoonidhi + EMIT** | GEE `HLS/L30+S30`, `EMITL2ARFL`; ASF `NISAR GCOV`; Bhoonidhi `LISS-4/EOS-04` | Separate per-sensor `.parquet` files | **`[PROPOSED-EXTRACTION]`**: HLS for 2-3 d 30 m trajectories; LISS-4 5.8 m for sub-0.2 ha plot purity; EMIT for narrowband WBI/PRI benchmark; NISAR/EOS-04 forward L/S/C-band post-2025 |
| **Stage 1F** | **Weather, CHIRPS v3, Soil & DEM Terrain** | Open-Meteo `IFS` / `ERA5_LAND_HOURLY`, **`CHIRPS v3` (`DAILY_RNL`, `DAILY_SAT`)**, **`WeatherStation` SQLite (`smartcane.db`)**, **`02f_` `COPERNICUS/DEM/GLO30`**, **`SoilGrids`/`OpenLandMap-soildb 30 m`**, **`MODIS/VIIRS/S3` regional context** | `weather_village_daily_v2.parquet`, `weather_station_local.parquet`, `soil_terrain_static_v2.parquet`, `regional_climate_context.parquet` | Mixed: `WeatherStation` + `02f_` are **`[AVAILABLE-NOT-INTEGRATED]`**; `CHIRPS v3` / `ERA5-Land` / `soildb 30 m` / `MODIS-VIIRS` regional baselines are **`[PROPOSED-EXTRACTION]`** (replaces 55 km `NASA POWER` + deprecated `CHIRPS v2`) |
| **Stage 3** | **Causal Derived & Custom Research Features** | Stage 1–2 immutable stores | `data/features/causal_indices.parquet` | **`[PROPOSED-RESEARCH]`**: computes strictly $t'<t$ `CWSI_causal`, `TVDI_scene`, `OPTRAM_W_causal`, `STSRPI`, `MRBT-WSI`, dynamic $K_c(f_{vc})$, and `CSA-ISI` |
| **Stage 4** | **Analysis-Ready Alignments** | Stage 1–3 outputs + **Ground Truth Registry** | `data/modeling/obs_aligned.parquet` & `daily_panel.parquet` | Rebuilds `30_`/`33_`/`44_`/`54_` without overwrites; attaches exact observation-gap ages, `is_interpolated=False` flags, & spatial support tier metadata |

---

## 4. Mandatory Data-Quality, Provenance & Uncertainty Schema

Every row exported by Stage 1 and preserved into Stage 4 **must** retain the following standardized audit block (extending what [`28_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/28_disha_s2_scene_level.py), [`08_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/08_landsat_thermal_cwsi.py), and [`30_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/30_disha_irrigation_observations.py) started):

| Column Group | Required Exact Fields | Purpose / Guardrail |
| :--- | :--- | :--- |
| **Identity & Time** | `plot_id`, `cc_number`, `source_acquisition_date`, `source_acquisition_utc`, `feature_processing_utc`, `alignment_target_date`, `staleness_days` | Enables strict `t' < t` causal auditing & prevents future lookahead |
| **Sensor & Version** | `sensor_id` (e.g. `S2A`, `S2B`, `L8`, `L9`, `S1A`, `ECO`), `collection_product_id`, `collection_version` (`C02_T1_L2`, `S2_SR_HARM`, `CHIRPS_V3_RNL`), `relative_orbit_or_pathrow`, `incidence_or_view_angle_deg` | Prevents drifting calibrations across sensor transitions (L8->L9, S2A/B/C, CHIRPS v2->v3) |
| **Scale & Support** | `native_resolution_m`, `grid_posting_m`, `spatial_support_tier` (`PLOT_10M`..`REGIONAL`), `extraction_geometry` (`full` vs `interior`) | Blocks mistaking 9 km ERA5 / 5.5 km CHIRPS / 100 m L8 TIR variance for true plot specificity |
| **Cloud & Mask Quality** | `cloud_mask_method` (`s2cloudless+SCL`, `QA_PIXEL_bitmask`, `ECO_QC`), `scene_cloud_cover_pct`, `plot_cloud_prob_mean`, `cloud_distance_mean_km`, `valid_pixel_count`, `expected_pixel_count`, `usable_plot_area_fraction` | Flags border-clipped or cloud-edge pixels (`usable_plot_area_fraction < 0.25` quarantined) |
| **Uncertainty & Missingness** | `missing_reason_code`, `is_gap_filled` (always `False` in raw tables), `within_plot_spatial_iqr`, `product_uncertainty` (e.g., Landsat `ST_QA_c`, SoilGrids `q05`/`q95`, OPTRAM edge $R^2$, causal history count `n_hist_obs`) | Feeds downstream confidence scoring and prediction intervals cleanly |

---

## 5. Missing-Data & Temporal Handling Rules

- **Cloud / Rain Gaps (Monsoon Jun–Sep):** Retain exact missingness (`NaN`) in extracted feature stores; rely explicitly on **Sentinel-1 Linear SAR (`RVI4S1`, `CR`, `sigma0_VV`)** + **meteorological forcing (`VPD`, `Rain`, `ET0`)** with modality decay weights (`alpha_k`) rather than linearly interpolating across a 60-day optical gap (`03b_` `limit_direction="both"` anti-pattern eliminated).
- **Backward Alignment (`asof_backward`):** For daily advisory or irregular-thermal fusion, join ONLY past observations (`0 <= t_target - t_obs <= max_staleness_days`), storing exact `staleness_days` as a model feature alongside `confidence_score`. Never use bidirectional (`±days`) windows at inference time.
- **Cold-Start History Burn-In:** When computing causal normalization (`OPTRAM`, `CWSI`, `SAR robust Z`), log `n_prior_obs`. Suppress normalized z-scores when `n_prior_obs < 10` (flagged `LOW_HISTORY_COLD_START`) so early 2019 anomalies do not inject noise.
