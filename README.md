# KIAAR Agricultural Intelligence & Precision Irrigation Research Workspace

> **Repository Status:** Local Git repository initialized on `main` (no remote configured, no commits created yet). Following a full codebase, index, external data, and repository audit, this project is upgrading toward a scientifically defensible **sugarcane growth stage estimation & precision irrigation advisory research platform**, centered on original multi-sensor agricultural indices across KIAAR plots. The five existing subprojects/workstreams are **not yet** integrated into a single operational application.

---

## 0. Research & Maintenance Architecture Documentation

Detailed technical audits, specifications, and governance proposals produced during the research upgrade planning phase live in [`docs/`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/):

| Document | Status / Scope Covered |
| :--- | :--- |
| [**Existing Feature & Dependency Audit**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/EXISTING_FEATURE_AUDIT.md) | Exhaustive audit of all 65 root `.py` scripts (`01_`–`55_`, `disha_*.py`), orphan datasets, subproject pipelines, missing execution links, & full raw-to-model dependency graph |
| [**Master Spectral & Agronomic Index Catalog**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/MASTER_INDEX_CATALOG.csv) | 40+ indices/features across existing, extracted-undocumented, available-unintegrated, candidate EO (`S2`, `S1`, `Landsat`, `HLS`, `ECOSTRESS`, `EMIT`, `NISAR`, `LISS-3/4`, `EOS-04`, `MODIS/VIIRS/S3`), and proposed custom research indices with exact math, approximations & limitations |
| [**External Data Source Catalog**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/EXTERNAL_DATA_SOURCE_CATALOG.csv) | Exact collection IDs, resolutions, update cadences, auth & GEE/API compatibility across GEE, CDSE/Sentinel Hub, AppEEARS, ASF, ISRO Bhoonidhi, **`CHIRPS v3`** (v2 migration), IMD, KSNDMC, GPM IMERG, ERA5-Land/Open-Meteo, SoilGrids/OpenLandMap, & field truth |
| [**Custom Agricultural Index Research**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/CUSTOM_INDEX_RESEARCH.md) | Literature gap synthesis + full 10-point formal specification of 3 original research candidates: **`STSRPI`** (Sugarcane Phenology), **`MRBT-WSI`** (Multi-Sensor Canopy Water Stress), & **`CSA-ISI`** (Crop-Stage-Aware Irrigation Stress) |
| [**Feature Extraction Architecture**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/FEATURE_EXTRACTION_ARCHITECTURE.md) | Unified causal multi-year extraction pipeline design preserving native resolution (`no fake downscaling`), `no silent interpolation`, cloud-vs-local storage rules, & complete provenance/QC/uncertainty schemas |
| [**Scientific Validation Strategy**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/VALIDATION_STRATEGY.md) | Plot-grouped, village-LOO, forward-year, & leave-one-season-out CV protocols, ablation ladder, VIF/SHAP, calibration, **anti-circularity separation from FAO-56 twin proxies**, & 5 mandatory field ground-truth collections |
| [**Repository Cleanup Candidates**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/maintenance/CLEANUP_CANDIDATES.md) | Zero-deletion review registry covering SHA-256 duplicates, overlapping scripts, debug stubs, empty files/dirs, legacy CSVs, redundant UIs, nested `.git` packs, & `.venv` bloat (`KEEP`/`ARCHIVE`/`REVIEW`/`SAFE-TO-DELETE`) |
| [**Repository Structure & Security Proposal**](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/maintenance/REPOSITORY_STRUCTURE_PROPOSAL.md) | Credential/secret audit, `>50/100 MB` file DVC vs LFS policy, history-preserving `git subtree` + `git filter-repo` nested repo cleanup, & target `src/kiaar` + `apps/` package layout |

---

## 1. Project Overview

This workspace brings together agricultural remote-sensing research, water-balance modeling, field weather/camera hardware prototypes, synthetic sensor pipelines, and farmer-facing irrigation demo applications centered on **sugarcane plots managed with KIAAR** across three villages in **Bagalkot district, Karnataka, India** (**Bisnal**, **Kesarkoppa**, and **Nagaral**; approximately `16.36°–16.40° N`, `75.05°–75.17° E`).

Currently, the repository contains:
1. **KIAAR / Disha Remote-Sensing & Water-Balance Research Pipeline (Root `01_`–`55_` Python scripts + `data/processed/`)** — Plot-level satellite Earth observation, gridded weather/soil ingestion, FAO-56 water-balance digital twin simulation, crop-cycle reconstruction, and machine learning validation experiments.
2. **SmartCane Demo Application (`SmartCane/`, nested Git repository on branch `Samya`)** — A FastAPI + PostgreSQL backend serving predictions from 5 trained Decision Tree `.joblib` models on a 252,518-row synthetic sensor sample, paired with a Flutter web/mobile client (`flutter_app/`) and an earlier standalone Kotlin/Jetpack Compose Android UI prototype (`app/`).
3. **Smart-Cane-Backend- (`Smart-Cane-Backend-/`, nested Git repository on branch `main`)** — An earlier modular data-engineering pipeline generating synthetic 15-pin hardware streams and ICAR/FAO-56 rule-based irrigation labels for a generic test node (`NODE_SC_01` at `12.5223, 76.897`).
4. **WeatherStation (`WeatherStation/`)** — A Windows field base-station daemon polling a local ESP32 sensor endpoint and a Logitech BRIO camera, queuing telemetry/images in SQLite (`smartcane.db`), and syncing to Google Sheets/Drive via a Google Apps Script Web App.
5. **SmartCane_Camera (`SmartCane_Camera/`)** — Standalone Windows DirectShow/OpenCV camera diagnostic and Logitech BRIO capture prototyping scripts.

---

## 2. Project Objectives & Problem Statement

Sugarcane cultivation in semi-arid regions such as Bagalkot requires careful irrigation scheduling across small, heterogeneous farm plots (averaging ~0.3–0.6 ha). Continuous plot-level soil-moisture probes and weather stations are not yet deployed across the 80 KIAAR plots.

### Current Research & Engineering Objectives
- **Evaluate open satellite and gridded weather/soil datasets** for plot-scale agricultural monitoring where individual fields are smaller than coarse reanalysis/microwave pixels (~9–50 km).
- **Construct an FAO-56 water-balance baseline ("digital twin")** and compare remote-sensing indicators (optical Sentinel-2, Sentinel-1 SAR, Landsat 8/9 thermal LST/CWSI, SMAP, CHIRPS) against simulated root-zone depletion.
- **Reconstruct multi-year sugarcane crop cycles and thermal time (GDD)** from satellite phenology without fabricating planting dates for ratoon crops.
- **Prototype end-to-end hardware telemetry and farmer advisory interfaces** (`WeatherStation/`, `SmartCane_Camera/`, `SmartCane/`, `Smart-Cane-Backend-/`).

### Planned Direction (Research Upgrade & Original Indices — Not Yet Implemented)
The primary objective going forward is a **scientifically defensible farm-specific sugarcane intelligence system** centered on **plot-scale crop growth stage estimation** and **calibrated stage-aware irrigation advisory**, anchored by **original custom agricultural indices** alongside multi-sensor satellite observations (Sentinel-2 Red-Edge/SWIR, linear Sentinel-1 SAR, Landsat/ECOSTRESS thermal, `CHIRPS v3`, ERA5-Land, and future NISAR L/S-band + ISRO Bhoonidhi sensors), soil hydraulics, and real field ground truth. Key status boundaries:
- **`[IMPLEMENTED]`:** Baseline causal 61-feature table (`44_`–`50_`), GEE monthly/weekly/scene S2 & weekly DESCENDING S1 pulls, Landsat CWSI v3, FAO-56 `depletion_mm` simulation (`03a_`–`03d_`), CHIRPS v2 (`47_`) & SMAP L4 (`52_`) experimental checks.
- **`[EXTRACTED-UNDOCUMENTED]`:** `Farm_Weather_2024.csv`, `Farm_Features_Final.csv`, `landsat_lst_observations.csv`, legacy pre-v4 crop cycles (missing producer scripts).
- **`[AVAILABLE-NOT-INTEGRATED]`:** `02e_` (Landsat optical), `02f_` (Copernicus DEM), `05_` (Open-Meteo 16-day forecast), `WeatherStation/` (live ESP32 + BRIO SQLite), `SmartCane/` & `Smart-Cane-Backend-` prototypes.
- **`[PROPOSED-EXTRACTION]`:** S2 SWIR canopy moisture (`NDMI`/`NMDI`/`GVMI`/`OPTRAM`), S2 `IRECI`/`S2REP`/`MSAVI2`/`PSRI`, Landsat same-scene `TVDI`, linear orbit-split S1 `RVI4S1`/`CR`/`DpRVI`, NASA AppEEARS `ECOSTRESS 70 m`, NASA `HLS`/`EMIT`, `CHIRPS v3` (`UCSB-CHC/CHIRPS/V3/DAILY_RNL` & `DAILY_SAT`), ISRO `LISS-4`/`EOS-04`/`NISAR`, & 30 m `OpenLandMap-soildb`.
- **`[PROPOSED-RESEARCH]`:** **`STSRPI`** (Thermal-Structural Red-Edge Phenology), **`MRBT-WSI`** (Cover-Deconvolved Optical-SAR-Thermal Water Stress), & **`CSA-ISI`** (Stage-Adaptive `Ky` & Ripening-Aware Irrigation Stress) — formal mathematical designs ready for ablation and field-truth validation.

---

## 3. Current Project Capabilities (Implemented vs. Experimental vs. Planned)

| Workstream / Component | Status | What Actually Works / Exists Now | Key Caveats / What Is Not Implemented |
|---|---|---|---|
| **Boundary cleaning & plot catalog (`01_`, `plots_master.*`)** | Implemented (executed) | Unified geospatial boundaries (`plots_master.gpkg`, `.geojson`, `plots_summary.csv`) for 80 polygons (`41.13 ha`) across 3 villages | Raw `data/raw/shapefiles_2018_19/` is absent; `79` vs `80` plot duplicate (`BE8` / `NH4`) awaits KIAAR sign-off |
| **GEE / Weather / Soil ingestion (`02a_`–`02d_`, `05a_`, `11_`, `14_`, `17_`, `28_`, `47_`, `52_`)** | Implemented (executed) | Pulls 2019–2025 Sentinel-2 (monthly, weekly, scene-level, red-edge, LAI), Sentinel-1 weekly SAR, OpenLandMap, NASA POWER, SoilGrids, CHIRPS, and SMAP | `02e_` (Landsat optical), `02f_` (Copernicus DEM terrain), and `05_` (Open-Meteo forecast) have no generated outputs in `data/processed/` |
| **FAO-56 Water Balance & Crop Cycles (`03a_`–`03d_`, `05b_`–`08_`)** | Implemented (research) | Computes daily `eto_mm`, NDVI-scaled `kc`/`etc_mm`, Saxton-Rawls hydraulics, daily `depletion_mm` in `master_daily.csv`, sequential crop cycles, bounded GDD, and VPD-aware Landsat thermal stress | Simulated water balance only (no field irrigation logs or soil-moisture probes); CWSI is local/relative (`cwsi_relative`), not field-calibrated |
| **Growth stage / health exports (`07_`, `09_`, `10_`, `12_`)** | Partially executed / Scripts only | `07_growth_stage_model.py` populates stage columns in `master_daily.csv` using day priors + GDD/NDVI corroboration | `09_`, `10_`, `12_` deliverable CSVs (`growth_predictions_80plots.csv`, `growth_health_scores.csv`, `crop_growth_index_80plots.csv`) do **not** exist in `data/processed/` |
| **Disha ML Irrigation Experiments (`35_`–`55_`)** | Experimental / Benchmarking | Benchmarked `RandomForest`, `ExtraTrees`, `HistGradientBoosting` predicting digital-twin `depletion_mm` on `2,294` Landsat dates (`77` plots); causal normalization & forward-year validation | **No trained production model exported**; forward-year predictive power is modest (`pooled R² = 0.144`, `ROC-AUC = 0.754`); `46_` is empty (`0 B`); `31_`/`55_` outputs absent |
| **SmartCane Demo App (`SmartCane/flutter_app` + `backend/`)** | Working Local Demo | FastAPI (`:8000`) + PostgreSQL (`smartcane_db`) + 5 `.joblib` Decision Trees + Flutter UI (`POST /login`, `GET /plots/{cc_number}`, `GET /plot/{plot_id}`) | **Uses replayed synthetic sensor rows** (`v4_sample_252k_rows.csv.gz`), village-level CC login only (no password check), `rain_3days = rainfall_mm * 3` approximation; no live IoT or satellite feed |
| **SmartCane Android Kotlin UI (`SmartCane/app/`)** | Static UI Prototype | Jetpack Compose screens + GeoJSON map parsing (`KIAAR_Cleaned_Farm_Boundaries.geojson`) + Cesium HTML view | Uses hardcoded KPI numbers (`68%` moisture, `82%` efficiency) and random sorting; disconnected from FastAPI backend |
| **Smart-Cane-Backend- (`Smart-Cane-Backend-/`)** | Earlier Data Pipeline | Generated Jan 2023 synthetic sensor stream (`744` hourly rows) + 18 engineered features + ICAR/FAO-56 rule labels (`master_dataset.csv`) | ML training, backend API, frontend, KML, GEE, and hardware checkboxes in its README remain unimplemented |
| **WeatherStation (`WeatherStation/`)** | Standalone Field Prototype | Polls ESP32 JSON (`/data`), captures BRIO images with light checks, stores in SQLite (`152` weather rows, `19` images), syncs via Google Apps Script | Disconnected from `SmartCane/` backend and root research pipeline |
| **SmartCane_Camera (`SmartCane_Camera/`)** | Standalone Camera Prototype | DirectShow camera discovery, brightness/contrast gating, test captures (`15` images) | Prototyping precursor overlapping `WeatherStation/` camera code; `src/main.py` is empty (`0 B`) |
| **Integrated Farm-Specific Growth & Irrigation Intelligence** | **Planned** | — | Future direction combining calibrated ground truth, satellite, soil, and weather data |

---

## 4. Complete Directory Structure

```text
KIAAR/
├── .git/                                   # Root Git repo (initialized on `main`, no commits/remotes)
├── .gitignore                              # Root ignore rules (venvs, caches, logs, secrets, temp/IDE)
├── .venv/                                  # Local Python 3.13.5 virtual environment (ignored)
├── __pycache__/                            # Root Python bytecode cache (ignored)
├── desktop.ini                             # Windows Explorer metadata (ignored)
│
├── 01_clean_boundaries.py ... 55_disha_temporal_ablation.py
├── disha_gdd_qc.py, disha_proxy_feature_test.py
│                                           # 65 root-level research & pipeline scripts (`46_*.py` is 0 B)
├── docs/
│   ├── research/                           # Existing audit, Index Catalog CSV, External Sources CSV, Custom Indices, Architecture, Validation
│   └── maintenance/                        # Zero-deletion cleanup audit & repository structure/DVC proposal
├── DISHA_PROGRESS.md                       # Progress notes on Disha remote-sensing enhancement
├── Farm_Weather_2024.csv                   # 219.36 MB hourly weather table for 80 plots across 2024
├── Farm_Features_Final.csv                 # 80-row plot spectral + terrain summary table
├── KIAAR_Master_Dataset_Catalog 2.xlsx     # Master dataset catalog, coverage matrix, cadence, CC map, QA log
├── all_data_sources_master (1) (1).xlsx    # Detailed source feasibility, access steps, & site coordinate notes
│
├── data/
│   └── processed/                          # 238.00 MB across 105 files (CSVs, GPKG, GeoJSON, PNG, JSON)
│       ├── soilgrids_wcs/                  # Empty directory (0 files; WCS intermediate folder)
│       ├── thermal_weather/                # Hourly NASA POWER & Open-Meteo CSVs per village (2019–2025)
│       └── thermal_weather_ifs/            # Hourly Open-Meteo ECMWF IFS weather/soil CSVs per village
│
├── KIAAR_Cleaned_Farm_Boundaries/          # Cleaned 80-record Shapefile in EPSG:4326 (WGS84)
├── new-2020 - Copy/                        # Raw village Shapefiles in EPSG:32643 (Bisnal 21, Kesarkoppa 15, Nagaral 45)
│                                           # Includes `Nagaral.shp...sr.lock` (ignored GIS lock file)
│
├── WeatherStation/                         # Field weather & camera station service (328.74 MB incl. .venv)
│   ├── .venv/                              # Python 3.13.15 environment (ignored)
│   ├── captures/2026/09/{17,21,23}/        # 19 captured field camera `.jpg` files (20.80 MB)
│   ├── logs/                               # `weather_station.log`, `startup.log` (ignored)
│   ├── __pycache__/                        # Bytecode cache (ignored)
│   ├── credentials.json, token.json        # Local Google OAuth files (ignored; do not commit)
│   ├── smartcane.db                        # SQLite buffer DB (152 weather_data rows, 19 camera_captures rows)
│   └── *.py, *.bat, requirements.txt, README_SETUP.txt
│
├── SmartCane_Camera/                       # Camera diagnostics & capture module (192.19 MB incl. .venv)
│   ├── .venv/                              # Python 3.10.9 environment (ignored)
│   ├── src/                                # `camera_manager.py`, `capture_service.py`, `light_checker.py`, tests, empty `main.py`
│   ├── captures/2026/09/09/                # 4 capture `.jpg` files (3.11 MB)
│   ├── test_captures/                      # 10 `.jpg` + 1 `.png` 4K BRIO test captures (9.05 MB)
│   └── brio_4k_test.py, camera_diagnostic.py, camera_test.py, device_list.py
│
├── SmartCane/                              # Nested Git repo (branch `Samya`, remote `MANASMORE/SmartCane`)
│   ├── .git/, .gradle/, .idea/, .artifacts/
│   ├── backend/                            # FastAPI API + PostgreSQL models + `seed_data.py`
│   │   ├── ml/                             # 5 trained Decision Tree `.joblib` models + `model_registry.json`
│   │   └── v4_sample_252k_rows.csv.gz      # 77.44 MB synthetic sensor dataset (252,518 rows, 2023–2025)
│   ├── flutter_app/                        # Flutter web/mobile frontend (`main.dart`, `api_service.dart`, `pubspec.yaml`)
│   └── app/                                # Kotlin Jetpack Compose Android prototype + `cesium_view.html` + GeoJSON/CSV assets
│
└── Smart-Cane-Backend-/                    # Nested Git repo (branch `main`, remote `khushihr-coder/Smart-Cane-Backend-`)
    ├── .git/
    ├── datasets/                           # `raw/`, `synthetic/`, `processed/`, `final/master_dataset.csv`, `metadata/`
    ├── preprocessing/                      # Weather, soil, crop reference cleaning scripts
    ├── generators/                         # `raw_sensor_generator.py`, `sensor_stream_generator.py`
    ├── feature_engineering/                # Weather, soil, irrigation feature scripts (plus tracked `__pycache__`)
    ├── decision_engine/                    # ICAR/FAO-56 rule-based labeling scripts (plus tracked `__pycache__`)
    └── docs/                               # Architecture docs & Jan-2023 data quality reports
```

---

## 5. Dataset Inventory

### A. Root-Level Tabular & Catalog Files
| File | Size | Dimensions / Scope | What It Represents |
|---|---:|---|---|
| `Farm_Weather_2024.csv` | 219.36 MB | 702,720 rows × 19 cols (`2024-01-01` to `2024-12-31`, hourly) | Hourly meteorological + soil moisture/temp variables for 80 KIAAR `Farm_ID`s (`80 × 8,784` leap-year hours). **Provenance caveat:** No generating script exists in this repo; column names (`Wind_U`, `Wind_V`, `SoilTemperature`, `SoilMoisture`, `SolarRadiation`) match ERA5-Land-style exports. |
| `Farm_Features_Final.csv` | 22.29 KB | 80 rows × 17 cols | Per-plot static summary of 9 spectral indices (`NDVI`, `EVI`, `SAVI`, `GNDVI`, `NDWI`, `NDMI`, `MSAVI`, `BSI`, `NDRE`) and 3 terrain attributes (`Elevation`, `Slope`, `Aspect`). **Provenance caveat:** Exact generating script and date/composite window are not present in this workspace. |
| `KIAAR_Master_Dataset_Catalog 2.xlsx` | 44.00 KB | 6 sheets | Consolidated ranked data catalog (38 candidate sources), Parameter Coverage Matrix, Prediction Cadence Feasibility, Free-Tier v1 Build Plan, Open-Meteo QA Log (`v1→v2`), and official 80-row Farm CC Mapping. |
| `all_data_sources_master (1) (1).xlsx` | 24.98 KB | 5 sheets | Team Summary, 54-source feasibility table, NASA AppEEARS / Bhoonidhi / GEE access guide, and site spatial metadata (`80 plots, 41.13 ha`). |

### B. Core `data/processed/` Datasets (`238.00 MB`, 105 files)
| Dataset / Folder | Size | Rows × Cols | Temporal Coverage | Represents |
|---|---:|---|---|---|
| `master_daily.csv` | 137.32 MB | 204,560 × 94 | `2019-01-01`–`2025-12-31` | Daily panel across 80 plots (`80 × 2,557` days): NASA POWER weather, SoilGrids, monthly S2 NDVI/NDWI, FAO-56 `eto_mm`/`kc`/`etc_mm`, Saxton-Rawls `theta_fc`/`theta_wp`, water-balance `depletion_mm`, cycle-aware GDD, growth stages, and Landsat thermal/CWSI v3 merges. |
| `weather_daily.csv` | 490.96 KB | 7,671 × 10 | `2019-01-01`–`2025-12-31` | Daily NASA POWER weather at 3 village centroids (`3 × 2,557` days). |
| `soil_properties.csv` | 9.60 KB | 80 × 9 | Static | ISRIC SoilGrids v2.0 thickness-weighted 0–30 cm properties (`phh2o`, `soc`, `clay`, `sand`, `silt`, `bdod`, `cec`, `nitrogen`) per plot (`soil_properties_rest_backup.csv` holds 1 backup row). |
| `openlandmap_soil.csv` | 5.00 KB | 80 × 7 | Static | GEE OpenLandMap soil baseline (`olm_clay`, `olm_sand`, `olm_soc`, `olm_bulkdensity`, `olm_ph`, `olm_fc_33kpa`) for 79 valid plots (1 plot missing in QC). |
| `ndvi_ndwi_monthly.csv` | 431.42 KB | 6,720 × 7 | 2019–2025 monthly | QA60-masked 10 m Sentinel-2 monthly median NDVI & NDWI (`80 × 84` months). |
| `ndvi_ndwi_weekly_phenology.csv` | 1.71 MB | 29,280 × 7 | `2019-01-01`–`2025-12-30` | `s2cloudless` (<40%) weekly Sentinel-2 NDVI/NDWI composites for crop-cycle inference. |
| `disha_s2_scene_level.csv` | 17.00 MB | 89,120 × 20 | `2019-01-02`–2025 | Scene-level Sentinel-2 observations (`ndvi`, `ndwi`, `ndre_b5/6/7`, `evi`, `lai`, cloud probability). |
| `disha_s2_rededge_monthly.csv` | 1.17 MB | 6,243 × 13 | 2019–2025 monthly | 20 m `s2cloudless` (<45%) monthly Sentinel-2 red-edge (`B5`, `B6`, `B7`, `B8A`) and NDRE composites. |
| `disha_s2_lai_monthly.csv` | 272.32 KB | 6,720 × 5 | 2019–2025 monthly | Fixed `s2cloudless` (<40%) monthly EVI-based LAI (`lai_mean`, `lai_count`). |
| `sentinel1_plot_weekly.csv` | 3.78 MB | 23,920 × 12 | `2019-01-01`–`2025-12-23` | Weekly descending Sentinel-1 SAR `VV`, `VH`, and `VV-VH` ratio (dB). |
| `sentinel1_soil_moisture_monthly.csv` | 276.16 KB | 6,560 × 5 | 2019–2025 monthly | Monthly Sentinel-1 VV backscatter proxy (`vv_backscatter_db`). |
| `landsat_lst_observations.csv` | 770.26 KB | 2,294 × 24 | `2019-02-07`–`2025-12-24` | Landsat 8/9 L2SP Land Surface Temperature (`lst_mean_c`, uncertainty, `delta_t_c`, uncalibrated `cwsi`). |
| `landsat_thermal_enhanced.csv` | 1.79 MB | 2,294 × 73 | `2019-02-07`–`2025-12-24` | Landsat thermal observations joined with Open-Meteo ECMWF IFS weather, water deficit, cycle state, and VPD-aware `cwsi_relative`. |
| `landsat_cwsi_monthly.csv` | 266.07 KB | 1,605 × 15 | 2019–2025 monthly | Monthly aggregated Landsat thermal / relative CWSI summary. |
| `thermal_weather/` (6 CSVs) | 18.24 MB | 61,368 each | `2019-01-01`–`2025-12-31` | Hourly NASA POWER & Open-Meteo weather at the 3 village centroids (`bisnal`, `kesarkoppa`, `nagaral`). |
| `thermal_weather_ifs/` (3 CSVs) | 14.41 MB | 61,368 each | `2019-01-01`–`2025-12-31` | Hourly Open-Meteo ECMWF IFS weather + 3-depth IFS soil moisture (`0-7`, `7-28`, `28-100 cm`) + `ifs_et0_mm`. |
| `crop_cycles_inferred*.csv`, `crop_cycles_qc.csv`, `crop_cycles_gdd_ready.csv`, `planting_dates_inferred.csv` | ~506 KB combined | 221–560 rows | 2019–2025 | Iterative satellite-inferred sugarcane cycle tables (`v1`–`v4`, QC flags, and GDD-bounded cycle table of 312 cycles). |
| `disha_*` feature, anomaly, alignment, QC, benchmark, fold & manifest files (~35 files) | ~26.2 MB | 1–61,938 rows | 2019–2025 | `disha_sentinel1_weekly_enhanced.csv` (8.16 MB), `disha_weekly_spectral_anomalies.csv` (4.26 MB), `disha_feature_universe*.csv` (98/108 cols), `disha_chirps_features.csv`, `disha_smap_features.csv`, `disha_temporal_history_features.csv`, `disha_irrigation_experiment_manifest.json`, and CV benchmark results. |

### C. Subproject Datasets
- **`SmartCane/backend/v4_sample_252k_rows.csv.gz`** (`77.44 MB` compressed; `252,518` rows × `58` cols; `2023-01-01` to `2025-12-31`): 6% time-based sample of synthetic/digital-twin sensor, environmental, and expert-label columns mapped to KIAAR `node_id`s.
- **`Smart-Cane-Backend-/datasets/`** (`1.36 MB` across 12 CSVs): Jan 2023 (`744` hourly rows) NASA POWER (`nasa_power_hourly_jan2023.csv.csv`), synthetic hardware pin simulator (`raw_sensor_stream.csv`, `sensor_stream_hourly.csv`), `engineered_features.csv`, `decision_output.csv`, `master_dataset.csv` (`744 × 77`), plus `crop_recommendation_clean.csv` (`2,200` rows from an external GitHub Crop-Recommender CSV).
- **`WeatherStation/smartcane.db`** (`60.00 KB`) & **`captures/`** (`20.80 MB`): `152` local ESP32 sensor rows (`weather_data`) and `19` Logitech BRIO images (`camera_captures`, `2026-09-17` to `2026-09-23`).
- **`SmartCane_Camera/captures/` & `test_captures/`** (`12.16 MB`): `15` camera test/capture images (`14` `.jpg`, `1` `.png`).

---

## 6. Climate, Weather, Agriculture & Satellite Data Sources

| Domain | Source Used in Code / Disk | Resolution & History | Notes & Verified Findings |
|---|---|---|---|
| **Weather (Root daily)** | NASA POWER (`power.larc.nasa.gov/api/temporal/daily/point`) | ~0.5° (~50 km), daily (`2019–2025`) | Pulled at 3 village centroids in `weather_daily.csv`. **Coarse grid:** All 80 plots see nearly identical values (effectively 1 weather cell). |
| **Weather (Hourly / IFS)** | Open-Meteo Archive & ECMWF IFS (`archive-api.open-meteo.com/v1/archive`) | ~9–11 km, hourly (`2019–2025`) | Used in `thermal_weather/` and `thermal_weather_ifs/` (`08_landsat_thermal_cwsi.py`). Catalog QA notes 6 distinct weather clusters across the 80 plots (still coarser than plot-to-plot ~0.3–0.6 ha variation). |
| **Rainfall (Satellite)** | UCSB CHIRPS Daily (`UCSB-CHG/CHIRPS/DAILY` via GEE) | ~5 km, daily (`2019–2025`) | Extracted in `47_disha_chirps_features.py`; tested in `48_` (`CHIRPS_status: TESTED_NEGLIGIBLE_INCREMENTAL_GAIN`). |
| **Soil Moisture (Global L4)** | NASA SMAP L4 (`NASA/SMAP/SPL4SMGP/008` via GEE) | ~9–11 km (`SCALE = 11000`), 3-hourly (`2019–2025`) | Extracted in `52_disha_smap_features.py`; explicitly documented in code as site-scale only, not plot-resolving. |
| **Soil Properties (Static)** | ISRIC SoilGrids v2.0 (WCS `maps.isric.org/mapserv`) & OpenLandMap (GEE) | 250 m, static (`0–30 cm` weighted / mapped layers) | SoilGrids texture/pH/SOC/BDOD/CEC/N present for all 80 plots (`soil_properties.csv`). OpenLandMap `33 kPa` FC pulled (`openlandmap_soil.csv`); OpenLandMap `1500 kPa` WP had weak/unverified asset coverage (`16_` QA). |
| **Optical Satellite** | ESA Sentinel-2 SR Harmonized (`COPERNICUS/S2_SR_HARMONIZED`) + `COPERNICUS/S2_CLOUD_PROBABILITY` | 10 m (`B2,B3,B4,B8`) & 20 m (`B5,B6,B7,B8A`), `2019–2025` | Monthly (`QA60` & `s2cloudless`), weekly (`s2cloudless`), and scene-level (`89,120` rows) extractions present. |
| **SAR Backscatter** | ESA Sentinel-1 GRD (`COPERNICUS/S1_GRD`, descending orbit) | ~10 m, weekly & monthly (`2019–2025`) | Relative moisture/canopy proxy (`VV`, `VH`, `VV-VH` dB); **not** calibrated volumetric soil moisture. |
| **Thermal Satellite** | Landsat 8 & 9 Collection 2 Tier-1 Level-2 (`LC08/LC09 C02 T1_L2`) | 30 m (resampled 100 m thermal), `2019–2025` | `2,294` plot observations across 80 plots in `landsat_lst_observations.csv` (pull script itself is not in the root directory). |
| **Terrain (Script only)** | Copernicus DEM (`COPERNICUS/DEM/GLO30_2024_1` via GEE) | 30 m, static | Script `02f_extract_terrain.py` exists, but `terrain_plot_features.csv` is not generated; `Farm_Features_Final.csv` already contains `Elevation`, `Slope`, `Aspect` from an unrecorded earlier export. |
| **Reference Frameworks** | FAO-56 Penman-Monteith, Saxton-Rawls (2006), ICAR / AICRP Co 86032, NOAA STAR VHI | Literature / equations | Used in `03a_`–`03d_`, `06_`, `07_`, `10_`, `12_`, and `Smart-Cane-Backend-`. |

---

## 7. Vegetation Indices, Spectral Features & Agricultural Indicators

Only formulas and columns verified directly in repository scripts and datasets are listed below:

- **Sentinel-2 Optical Indices (verified in `02b_`, `05a_`, `14_`, `17_`, `28_`):**
  - **NDVI (10 m):** `(B8 - B4) / (B8 + B4)` (also `NDVI_RE = (B8A - B4) / (B8A + B4)` at 20 m in `14_`).
  - **NDWI (McFeeters Green–NIR, 10 m):** `(B3 - B8) / (B3 + B8)` (and `(B3 - B8A) / (B3 + B8A)` at 20 m in `14_`).
  - **Red-Edge NDRE (`14_`, `28_`):** `NDRE_B5 = (B8A - B5)/(B8A + B5)` (or `B8/B5` in `28_`), `NDRE_B6` (`B8A/B6` or `B8/B6`), `NDRE_B7` (`B8A/B7` or `B8/B7`).
  - **EVI (`17_`, `28_`):** `2.5 * (B8 - B4) / (B8 + 6*B4 - 7.5*B2 + 1)`.
  - **Empirical LAI (`17_`, `28_`):** `LAI = max(0, 3.618 * EVI - 0.118)` (Boegh empirical relation; not ESA SNAP radiative-transfer LAI).
  - **Temporal/Anomaly Optical Features (`13_`, `54_`):** Plot × calendar-month median/MAD robust z-scores, historical percentiles, and per-day changes between consecutive observations.
- **Pre-exported Indices in `Farm_Features_Final.csv`:** Also includes `SAVI`, `GNDVI`, `NDMI`, `MSAVI`, and `BSI` alongside `NDVI`, `EVI`, `NDWI`, `NDRE` (exact generating formulas/scripts are not present in this workspace).
- **Sentinel-1 SAR Indicators (`02d_`, `13_`, `25_`, `27_`):** `vv_mean_db`, `vv_median_db`, `vh_mean_db`, `vh_median_db`, `vv_vh_ratio`, plot-relative robust z-scores (`sar_vv_robust_z`, and strictly causal historical variant `sar_vv_robust_z_causal` in `44_`), 7-day/28-day changes, and `sar_moisture_change_score`.
- **Thermal Stress Indicators (`08_`, `13_`, `44_`):**
  - `delta_t_c = LST - Tair`
  - Uncalibrated `cwsi` using fixed bounds (`LL = -2 °C, UL = +5 °C`) — flagged in `08_` as saturating near `1.0` because observed `DeltaT` averages ~`+10 °C`.
  - `cwsi_relative` (`(DeltaT - lower_envelope) / (upper_envelope - lower_envelope)` modeled against VPD) and `thermal_stress_percentile` (with causal historical-only versions computed in `44_`).
- **FAO-56 Water Balance & Agronomic Indicators (`03a_`–`03d_`, `06_`, `07_`):** `eto_mm` (Penman-Monteith), `kc` (linearly scaled ~`0.4`–`1.25` from 5th/95th NDVI percentiles), `etc_mm = eto_mm * kc`, Saxton-Rawls `theta_fc` & `theta_wp`, `taw_mm`, `raw_mm`, simulated `depletion_mm`, `deep_percolation_mm`, `irrigation_net_mm`, bounded cycle-aware `gdd_accumulated`, and 4-stage sugarcane classification (`Germination` 0–35d, `Tillering` 36–100d, `Grand Growth` 101–270d, `Maturity` 271+d).
- **Multi-window Weather & Persistence Features (`32_`, `47_`):** 3d, 7d, 14d, and 30d rolling sums/means/counts (`precip_sum_*`, `et0_sum_*`, `vpd_mean_*`, `vpd_max_*`, `heat_days_*`, `precip_minus_et0_*`), `days_since_last_rain_daily`, `consecutive_dry_days_daily`, and CHIRPS equivalents.

---

## 8. Existing Scripts & Processing Pipelines

### A. Root Research & Pipeline Scripts (65 `.py` files)

| Stage / Group | Scripts | Output Status in `data/processed/` | Purpose |
|---|---|---|---|
| **1. Geospatial Setup** | `01_clean_boundaries.py` | **Present** (`plots_master.*`, `plots_summary.csv`) | Deduplicate, repair, and project village shapefiles (note: reads absent `data/raw/shapefiles_2018_19/`). |
| **2. Data Ingestion** | `02a_fetch_weather_soil.py`, `02b_fetch_satellite.py`, `02d_fetch_sentinel1.py`, `05a_fetch_weekly_phenology.py`, `11_fetch_new_sources.py`, `14_disha_s2_rededge_s2cloudless.py`, `17_disha_s2_lai_fixed.py`, `28_disha_s2_scene_level.py`, `47_`/`47b_`/`47c_`, `51a_`/`52_` | **Present** (except `11_`'s `sentinel2_lai_monthly.csv`, superseded by `17_`) | Fetches NASA POWER, SoilGrids WCS, Sentinel-2 (monthly/weekly/scene/red-edge/LAI), Sentinel-1 weekly/monthly, OpenLandMap, CHIRPS, and SMAP via GEE. |
| **2b. Unexecuted Ingestion** | `02e_fetch_landsat_optical.py`, `02f_extract_terrain.py`, `05_fetch_weather_forecast.py` | **Missing outputs** | Written scripts for Landsat optical (`02e_`), Copernicus 30 m DEM (`02f_`), and Open-Meteo 16-day forecast (`05_`); outputs not present on disk. |
| **3. Water Balance & Phenology** | `02c_merge_and_validate.py`, `03a_`–`03d_`, `03e_plot_sanity_check.py`, `05b_reconstruct_crop_cycles.py`, `05c_qc_crop_cycles.py`, `06_compute_gdd.py`, `07_growth_stage_model.py`, `08_landsat_thermal_cwsi.py` | **Present** (`master_daily.csv`, `crop_cycles_*`, `landsat_thermal_enhanced.csv`, sanity PNG) | Builds daily panel, FAO-56 water balance digital twin, sequential crop cycles, bounded GDD, stage classification, and VPD-aware thermal stress. |
| **4. App Export / Growth Index (Unexecuted)** | `04a_build_ml_dataset.py`, `09_growth_predictions_export.py`, `10_growth_health_score.py`, `12_crop_growth_index_final.py` | **Missing outputs** | Scripts written to export `ml_dataset.csv`, `growth_predictions_80plots.csv`, `growth_health_scores.csv`, and `crop_growth_index_80plots.csv`; none exist on disk. |
| **5. Disha Feature Fusion & QC** | `13_`, `15_`, `16_`, `22_`, `24_`, `25_`, `27_`, `29_`, `30_`, `32_`, `33_`, `34_`, `42_`, `44_`, `50_`, `54_`, `disha_gdd_qc.py` | **Present** (except `31_disha_temporal_irrigation_features.py`) | Aligns Sentinel-1, Sentinel-2 scene-level, and weather windows to Landsat thermal dates; enforces strictly causal historical normalization (`44_`); freezes 61-feature manifest (`50_`). |
| **6. ML Validation & Ablation** | `26_`, `35_`–`41_`, `43_`, `48_`, `49_`, `53_`, `55_`, `disha_proxy_feature_test.py` | **Present** (except `55_` summary; `46_` is `0 B` empty) | Evaluates RF/ET/HGB models across plot-grouped nested CV (`GroupKFold`) and forward-year splits; tests threshold alerts (`40_`), CHIRPS (`48_`), SMAP (`53_`), and temporal deltas (`54_`/`55_`). |

### B. Subproject Pipelines
- **`WeatherStation/`:** `main.py` orchestrates 60 s ESP32 reads (`weather_service.py`), 10 min / 30 s BRIO camera captures (`capture_service.py`, `camera_manager.py`, `light_checker.py`), SQLite persistence (`database.py`), and 30 s retry sync (`google_sync.py`) via `START_WEATHER_STATION.bat` / `START_HEADLESS.bat`.
- **`SmartCane_Camera/`:** Standalone `brio_4k_test.py`, `camera_diagnostic.py`, `camera_test.py`, `device_list.py`, and `src/{camera_manager,capture_service,light_checker}.py` (+ unit tests).
- **`SmartCane/backend/`:** `seed_data.py` loads `KIAAR_Cleaned_Farm_Boundaries.geojson` + `v4_sample_252k_rows.csv.gz`, runs `ml_inference.py`, and populates PostgreSQL; `main.py` exposes FastAPI endpoints.
- **`Smart-Cane-Backend-/`:** `preprocessing/` -> `generators/` -> `feature_engineering/` -> `decision_engine/` -> `datasets/final/master_dataset.csv`.

---

## 9. Existing Machine Learning Components

There are **two completely separate ML tracks** in this workspace, plus rule-based systems:

1. **Disha Research Benchmarks (`35_`–`43_`, `48_`–`55_`) — Evaluation Scripts Only (No Saved Models):**
   - **Models Evaluated:** `RandomForestRegressor`, `ExtraTreesRegressor`, `HistGradientBoostingRegressor`, and `DummyRegressor` (`scikit-learn`).
   - **Target:** `depletion_mm` (`water_deficit_mm`) simulated by the FAO-56 water-balance digital twin (`03d_`), evaluated on `2,294` Landsat thermal-date rows across `77` plots (and thresholded into a binary high-irrigation-need classification alert).
   - **Observed Metrics:**
     - Plot-grouped 5-fold nested `GroupKFold` CV (`39_disha_irrigation_decision_folds.csv`): test `RMSE` `17.98–19.87 mm`, test `R²` `0.196–0.374`, `ROC-AUC` `0.833–0.871`.
     - Strict causal forward-year validation (`41_disha_time_aware_folds.csv` & `disha_irrigation_experiment_manifest.json`, training 2019–`Y-1` and testing year `Y` across `2022–2025`): pooled `RMSE = 22.13 mm`, `MAE = 17.62 mm`, `R² = 0.144`, `F1 = 0.416`, `ROC-AUC = 0.754`, `PR-AUC = 0.523` (demonstrating significant year-to-year drift and explaining why causal normalization and feature ablation were investigated).
   - **Artifact Status:** Validation metrics and predictions CSVs exist, but **no `.joblib` / `.pkl` models are saved or deployed** from this research pipeline.

2. **SmartCane Demo Models (`SmartCane/backend/ml/*.joblib`) — Serialized Decision Trees:**
   - **Files:** `model_irrigation_required.joblib`, `model_priority.joblib`, `model_water_required_litres.joblib`, `model_irrigation_duration_mins.joblib`, `model_confidence_score.joblib`, plus `model_registry.json` and `conversions_priority.json`.
   - **Training Basis (`model_registry.json`):** 5 Decision Tree models trained on 27 synthetic/agronomic features from the `252,518`-row (6%) time-based sample (`v4_sample_252k_rows.csv.gz`, train `2023–2024` / test `2025`). High reported test scores (`0.9995` accuracy for `irrigation_required`, `0.9535` R² for water/duration) reflect learning from a synthetic/rule-labeled digital-twin dataset rather than live field measurements.
   - **Version Note:** `SmartCane/README.md` documents that these `.joblib` files were saved under `scikit-learn 1.8.0` while `SmartCane/backend/requirements.txt` pins `scikit-learn==1.5.0`.

3. **Rule-Based / Heuristic Systems:**
   - `07_growth_stage_model.py`: Rule-based stage windows (`days_since_cycle_onset`) corroborated with GDD and NDVI (no supervised field-stage labels).
   - `Smart-Cane-Backend-/decision_engine/`: Deterministic ICAR/FAO-56 rule system.

---

## 10. Geospatial Data & Farm Boundary Information

- **Site Coordinates:** Three villages in Bagalkot district, Karnataka:
  - **Bisnal:** ~`16.3953° N, 75.0551° E` (`21` plots, `6.82 ha`)
  - **Kesarkoppa:** ~`16.3920° N, 75.0855° E` (`15` plots, `6.26 ha`)
  - **Nagaral:** ~`16.3637° N, 75.1727° E` (`44` plots in `plots_master.gpkg`, `28.06 ha`)
- **Boundary Files on Disk:**
  - `new-2020 - Copy/`: 3 village Shapefiles in `EPSG:32643` (WGS 84 / UTM Zone 43N): `Bisnal.shp` (21), `kesarkoppa.shp` (15), `Nagaral.shp` (45) = **81 raw polygons**.
  - `data/processed/plots_master.gpkg` (`EPSG:32643`) & `plots_master.geojson` (`CRS84`): **80 polygons** totaling **`41.1324 ha`**, assigned global IDs (`bisnal_001`–`021`, `kesarkoppa_001`–`015`, `nagaral_001`–`044`).
  - `KIAAR_Cleaned_Farm_Boundaries/` (`EPSG:4326` Shapefile, 80 records) & `SmartCane/app/src/main/assets/KIAAR_Cleaned_Farm_Boundaries.geojson` (`80` MultiPolygon features, `79` unique `ID`s) + `Farm_CC_Mapping.csv` (`80` rows mapping CC numbers `100218xx` Bisnal, `102101xx` Kesarkoppa, `102786xx` Nagaral).
- **Documented Plot-Count Discrepancy (79 vs. 80 vs. 81):**
  - `01_clean_boundaries.py` dropped 1 exact duplicate `NH4` polygon in `Nagaral` (`81 → 80`), **but** `plots_master.gpkg` still retains two distinct `BE8` polygons in Bisnal (`bisnal_008` at `0.0877 ha` and `bisnal_009` at `0.3279 ha`).
  - Meanwhile, `KIAAR_Cleaned_Farm_Boundaries.geojson` retains a duplicate `('Nagaral', 'NH4')` pair and `7_Bisnal_farm_18_19_NEW` (`BE8`, `0.2167 ha`), and `KIAAR_Master_Dataset_Catalog 2.xlsx` confirms the official registry likely represents **79 unique physical plots** awaiting KIAAR sign-off.

---

## 11. External Integrations & APIs

| Integration | Where Used | Auth / Configuration |
|---|---|---|
| **Google Earth Engine (GEE)** | `02b_`, `02d_`, `02e_`, `02f_`, `05a_`, `11_`, `14_`, `17_`, `28_`, `47_`, `51a_`, `52_` | Project ID `utopian-bonito-467617-p4`; requires local `ee.Authenticate()` |
| **NASA POWER REST API** | `02a_fetch_weather_soil.py`, `Smart-Cane-Backend-` | Keyless public REST endpoint (`power.larc.nasa.gov/api/temporal/daily/point`) |
| **ISRIC SoilGrids WCS** | `02a_fetch_weather_soil.py` | Keyless OGC WCS (`maps.isric.org/mapserv`) fallback for paused REST API |
| **Open-Meteo Archive & Forecast APIs** | `05_fetch_weather_forecast.py`, `08_landsat_thermal_cwsi.py` | Keyless REST (`archive-api.open-meteo.com`, `api.open-meteo.com`; non-commercial free tier) |
| **ESP32 Local HTTP Endpoint** | `WeatherStation/weather_service.py` | Local LAN HTTP JSON endpoint (`ESP32_DATA_URL` in `WeatherStation/config.py`) |
| **Google Apps Script Web App (Sheets/Drive)** | `WeatherStation/google_sync.py` | `GOOGLE_WEB_APP_URL` + shared `GOOGLE_WEB_APP_SECRET` (`WeatherStation/config.py`); local `credentials.json` & `token.json` also present |
| **FastAPI + PostgreSQL** | `SmartCane/backend/` & `SmartCane/flutter_app/` | Local HTTP `:8000` + PostgreSQL `:5432` (`smartcane_db`) |
| **Google Maps Compose & CesiumJS** | `SmartCane/app/` (Kotlin prototype) | `com.google.maps.android:maps-compose` & Cesium ion token in `cesium_view.html` |

---

## 12. Software Requirements & Dependencies

- **Root Research Environment (`.venv/`, Python `3.13.5`):**
  - Installed packages observed: `earthengine-api` (`1.7.42`), `geopandas` (`1.1.4`), `pandas` (`3.0.5`), `numpy` (`2.5.3`), `scikit-learn` (`1.9.0`), `scipy` (`1.18.1`), `shapely` (`2.1.2`), `pyproj` (`3.8.0`), `fiona` (`1.10.1`), `pyogrio` (`0.13.0`), `rtree` (`1.4.1`), `requests` (`2.34.2`), `joblib` (`1.6.0`).
  - **Missing from root `.venv/`:** `rasterio` (imported by `02a_fetch_weather_soil.py`) and `matplotlib` (imported by `03e_plot_sanity_check.py`). No root `requirements.txt` or `pyproject.toml` exists yet.
- **`WeatherStation/` (`WeatherStation/.venv/`, Python `3.13.15`):**
  - `WeatherStation/requirements.txt`: `requests`, `opencv-python`, `numpy`, `pygrabber`, `google-api-python-client`, `google-auth`, `google-auth-httplib2`, `google-auth-oauthlib`. (Windows DirectShow required for `pygrabber`/BRIO camera.)
- **`SmartCane_Camera/` (`SmartCane_Camera/.venv/`, Python `3.10.9`):**
  - Installed: `opencv-python` (`5.0.0.93`), `numpy` (`2.2.6`), `pygrabber` (`0.2`), `comtypes` (`1.4.16`).
- **`SmartCane/backend/` (`SmartCane/backend/requirements.txt`, Python `3.11` recommended):**
  - `fastapi==0.111.0`, `uvicorn==0.30.1`, `sqlalchemy==2.0.30`, `geoalchemy2==0.15.1`, `psycopg2-binary==2.9.9`, `pydantic==2.7.3`, `geopandas==0.14.4`, `shapely==2.0.4`, `pandas==2.2.2`, `joblib==1.4.2`, `scikit-learn==1.5.0`, plus local PostgreSQL (`smartcane_db`).
- **`SmartCane/flutter_app/` (`pubspec.yaml`):**
  - Dart SDK `>=3.0.0 <4.0.0`, Flutter, `flutter_map: ^6.1.0`, `latlong2: ^0.9.0`, `http: ^1.2.1`.
- **`SmartCane/app/` (`gradle/libs.versions.toml`):**
  - AGP `9.3.1`, Kotlin `2.4.10`, Java `21`, `compileSdk 37`, Jetpack Compose BOM `2026.06.01`, Google Maps Compose `8.4.0`.

---

## 13. Current Setup & Execution Instructions (By Workstream)

> **Important:** Do **not** run scripts blindly without verifying paths—some scripts expect `data/raw/shapefiles_2018_19/` (absent) or write to `data/processed/master_daily.csv` in place, and GEE scripts require authenticated Earth Engine credentials for project `utopian-bonito-467617-p4`.

### A. Root Research Scripts (Read-Only / Inspection Safe First)
1. Activate or configure Python with `pandas`, `numpy`, `scikit-learn`, `geopandas`, `earthengine-api` (plus `rasterio` if re-running `02a_`, `matplotlib` if running `03e_`).
2. For Google Earth Engine scripts (`02b_`, `02d_`, `05a_`, `14_`, `17_`, `28_`, `47_`, `52_`): authenticate once with `python -c "import ee; ee.Authenticate()"`.
3. Offline Disha benchmarking/validation scripts (`35_`–`44_`, `48_`–`50_`, `53_`, `54_`) operate directly on existing files in `data/processed/`.

### B. SmartCane Demo App (`SmartCane/`)
Per `SmartCane/README.md`:
1. Ensure PostgreSQL is running locally with database `smartcane_db` matching `SmartCane/backend/database.py`.
2. In `SmartCane/backend/` (using Python 3.11):
   ```powershell
   py -3.11 -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python seed_data.py
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```
3. In `SmartCane/flutter_app/` (pointing `lib/api_service.dart` to `http://127.0.0.1:8000` for Chrome):
   ```powershell
   flutter pub get
   flutter run -d chrome
   ```
4. Demo CC logins configured in `SmartCane/backend/main.py`: `100218` (Bisnal), `102101` (Kesarkoppa), `102786` (Nagaral), password ignored.

### C. WeatherStation (`WeatherStation/`)
Per `WeatherStation/README_SETUP.txt`:
- Intended for field hardware with an accessible ESP32 endpoint (`ESP32_DATA_URL`), attached Logitech BRIO camera, and configured Google sync credentials (`WeatherStation/credentials.json` / `token.json` / Web App settings). Launched on Windows via `WeatherStation/START_WEATHER_STATION.bat` or `WeatherStation/START_HEADLESS.bat`.

---

## 14. Data Limitations, Security Caveats & Known Issues

1. **No Ground-Truth Field Measurements in Modeling:** Neither root validation (`35_`–`55_`) nor `SmartCane/backend/ml/` uses real field soil-moisture probes, yield measurements, or irrigation logs as targets—targets are FAO-56 water-balance simulations (`depletion_mm`) or synthetic sensor stream labels (`v4_sample_252k_rows.csv.gz`).
2. **Coarse Spatial Resolution vs. Small Plots:** Average plot area is ~0.3–0.6 ha, whereas NASA POWER (~50 km), SMAP (~9–11 km), Open-Meteo ERA5-Land/IFS (~9–11 km), and CHIRPS (~5 km) cannot resolve plot-to-plot weather/moisture variability.
3. **Thermal & Optical Limitations:** Uncalibrated fixed-limit CWSI saturates at ~1.0 (`08_` uses relative VPD envelopes instead); monsoon months (Jul–Sep) suffer cloud gaps in Sentinel-2; empirical `LAI = 3.618*EVI - 0.118` is uncalibrated locally; Sentinel-1 SAR is relative backscatter only.
4. **Missing Provenance & Unexecuted Scripts:**
   - No generating scripts or metadata exist in the repo for `Farm_Weather_2024.csv`, `Farm_Features_Final.csv`, or `landsat_lst_observations.csv`.
   - `data/raw/shapefiles_2018_19/` (referenced by `01_`) and `real_farm_master.csv` (referenced in the Excel catalog) are absent.
   - Outputs for `02e_`, `02f_`, `04a_`, `05_`, `09_`, `10_`, `12_`, `31_`, and `55_` are absent from `data/processed/`; `46_disha_target_dependency_audit.py` and `SmartCane_Camera/src/main.py` are 0 bytes; `data/processed/soilgrids_wcs/` is empty.
5. **Plot Registry Conflicts:** `79` vs `80` vs `81` polygon discrepancies (`BE8` split/collision and `NH4` duplication) remain unresolved across `plots_master.gpkg`, `KIAAR_Cleaned_Farm_Boundaries.geojson`, and `Farm_CC_Mapping.csv`.
6. **Security & Repository Hygiene Concerns (Do Not Commit Before Remediating):**
   - `WeatherStation/config.py` contains a hardcoded `GOOGLE_WEB_APP_SECRET` (plus Web App URL, Sheet ID, and local ESP32 IP).
   - `WeatherStation/credentials.json` and `WeatherStation/token.json` exist locally (ignored by root `.gitignore`, must remain untracked).
   - `SmartCane/app/src/main/assets/cesium_view.html` contains a hardcoded JWT-like `CESIUM_TOKEN` (already tracked in nested `SmartCane/.git`).
   - `SmartCane/backend/database.py` uses default hardcoded local PostgreSQL connection credentials in code and `SmartCane/README.md`.
   - Two nested `.git` repositories (`SmartCane/` and `Smart-Cane-Backend-/`) exist inside the root repository (`SmartCane/.git` is ~182 MB and tracks the 77.44 MB `v4_sample_252k_rows.csv.gz`; `Smart-Cane-Backend-/.git` tracks `__pycache__/*.pyc`).

---

## 15. Current Development Status

The repository is at an **active exploratory R&D + multi-prototype stage**:
- **Root Research:** Extensive multi-source Earth observation assembly and causal/temporal ablation studies (`01_`–`55_`) are complete through feature manifest freezing (`50_`) and CHIRPS/SMAP/temporal-delta evaluations (`47_`–`54_`).
- **Applications & Hardware:** `SmartCane/` (Flutter + FastAPI demo), `WeatherStation/` (ESP32 + BRIO + Google sync), `SmartCane_Camera/`, and `Smart-Cane-Backend-/` exist as separate standalone prototypes with no shared ingestion/ML pipeline yet.
- **Data Versioning:** Large CSV/gz files (`Farm_Weather_2024.csv`, `master_daily.csv`, `v4_sample_252k_rows.csv.gz`) exceed ordinary Git limits; DVC (or Git LFS) has not yet been configured.

---

## 16. Recommended Implementation Roadmap (Next Execution Phases — Pending Owner Sign-off)

1. **Governance, Security & Boundaries (`Phase P0`):** Approve deletions/archives in [`CLEANUP_CANDIDATES.md`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/maintenance/CLEANUP_CANDIDATES.md), rotate & externalize exposed `CESIUM_TOKEN`/`GOOGLE_WEB_APP_SECRET`/DB credentials, configure DVC for `>5 MB` artifacts (`Farm_Weather_2024.csv`, `data/processed/`, `v4_sample_252k_rows.csv.gz`), and lock one canonical plot registry resolving the `BE8`/`NH4` 79-vs-80 polygon collision.
2. **Ground-Truth Collection Initiation (`GT-1`–`GT-5`):** Launch structured field logging (planting/ratoon dates, variety, biweekly stages, real pump/irrigation logs, multi-depth TDR moisture probes, SHC/lab `FC`/`WP`, harvest t/ha + Brix/CCS) and wire in live [`WeatherStation/`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/) ESP32 SQLite telemetry.
3. **Unified Causal Sensor Extraction (`Stage 1`):** Execute un-run extractors (`02e_`, `02f_`, `05_`), upgrade S2 scene extraction (`SWIR`/`NDMI`/`OPTRAM`/`IRECI`/`S2REP`/`PSRI`/`MSAVI2` + 10 m vs 20 m pixel masks), fix S1 linear-power orbit separation (`RVI4S1`/`CR`), migrate `CHIRPS v2 -> v3`, replace 55 km `NASA POWER` with `ERA5-Land`/Open-Meteo, and add `ECOSTRESS 70 m` via AppEEARS + `ISRO LISS-4` / `EMIT` checks.
4. **Custom Index Evaluation & Model Validation:** Compute causal **`STSRPI`**, **`MRBT-WSI`**, and **`CSA-ISI`** in strict `t' < t` form; run Tier 1/2 ablation & plot-grouped + forward-year + leave-one-season-out CV benchmarks before Tier 3 field calibration and integration into `SmartCane/`.
