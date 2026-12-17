# Repository Cleanup Audit & Candidate Action Registry

> [!CAUTION]
> **DO NOT EXECUTE DELETIONS AUTOMATICALLY.** Zero files or directories have been deleted, moved, or altered in this audit. Every `SAFE-TO-DELETE`, `ARCHIVE`, or `REVIEW` entry below awaits explicit project owner approval. Furthermore, **NEVER delete original source datasets or shapefiles merely because derived/processed CSVs exist**, and **NEVER treat different spatial/temporal sensors (`monthly` vs `weekly` vs `scene`, `ERA5` vs `POWER`, `CHIRPS` vs `SMAP`) as automatic duplicates.**

---

## Executive Summary of Workspace Footprint

Total unignored workspace footprint sits at **`~1.80 GB`** across **`23,984` files** (excluding root `.git`), dominated by:
- **Python virtual environments (`.venv` across 3 locations):** `23,509` files / `1,146.6 MB` (`~1.07 GB`)
- **Project source code, datasets & media captures:** `371` files / `599.8 MB` (`~572 MB`), of which [`Farm_Weather_2024.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/Farm_Weather_2024.csv) (`219.4 MB`), [`master_daily.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/data/processed/master_daily.csv) (`137.3 MB`), [`v4_sample_252k_rows.csv.gz`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/backend/v4_sample_252k_rows.csv.gz) (`77.4 MB`), and camera `.jpg`/`.png` captures (`~31 MB`) account for ~`465 MB`.
- **Two nested independent `.git` directories (`SmartCane/.git` & `Smart-Cane-Backend-/.git`):** `58` files / `190.8 MB` (`~182 MiB` pack in `SmartCane`).

---

## A. Exact Duplicate Files (Verified via SHA-256)

No huge data files share identical byte hashes across the core `417` project files. Four exact-hash groups exist:

| Relative Path | Size | SHA-256 Prefix | Purpose | Referenced By | Reproduced Elsewhere | Unique Info | Breaks Anything if Deleted | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `new-2020 - Copy/Bisnal.prj`, `kesarkoppa.prj`, `Nagaral.prj` | 401 B × 3 | `efec41ae67` | ESRI WKT projection (`WGS_1984_UTM_Zone_43N`) per village shapefile | GIS / GeoPandas readers | Yes (all 3 share identical CRS) | CRS sidecar per `.shp` | **YES** (breaks shapefile CRS auto-detection!) | **`KEEP`** | High | Mandatory sidecar file per shapefile triplet even when bytes match |
| `KIAAR_Cleaned_Farm_Boundaries/KIAAR_Cleaned_Farm_Boundaries.cpg` & `new-2020 - Copy/{Bisnal,kesarkoppa,Nagaral}.cpg` | 5 B × 4 | `3ad3031f55` | Shapefile DBF encoding tag (`UTF-8`) | Shapefile drivers | Content only | Character encoding sidecar | Possibly (non-ASCII warnings) | **`KEEP`** | High | Standard GIS shapefile companion sidecar |
| `SmartCane/app/src/main/res/mipmap-anydpi/ic_launcher.xml` & `ic_launcher_round.xml` | 348 B × 2 | `e7c073fbec` | Android adaptive launcher icon descriptors | `AndroidManifest.xml` | Identical adaptive icon spec | Android resource | **YES** (breaks Android Gradle build!) | **`KEEP`** | High | Android manifest requires separate round vs standard XML keys |
| Zero-byte files (`e3b0c44298`) | 0 B × 5 | `e3b0c44298` | See Category D below | See Category D | — | — | See Category D | See Cat D | High | Empty files analyzed individually in Category D |

---

## B. Overlapping / Superseded Scripts

| Relative Path | Size | Purpose | Referenced By | Output Reproduced Elsewhere | Unique Info | Breaks Anything if Deleted | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `25_disha_s1_thermal_aligned.py` | 11,351 B | Earlier backward S1-to-thermal aligner | [`26_disha_feature_ablation_v2.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/26_disha_feature_ablation_v2.py) | Largely superseded by `27_disha_sar_features_final.py` | Earlier schema logic | Breaks `26_` unless `26_` updated or frozen | **`ARCHIVE`** | High | `27_` fixes true 7d/28d SAR lag gaps; move `25_` to `scripts/legacy/` after updating `26_` |
| `31_disha_temporal_irrigation_features.py` | 10,340 B | Unexecuted obs-history feature script (`disha_irrigation_temporal_features.csv` `[MISSING]`) | None | Superseded cleanly by `54_disha_temporal_history_features.py` | Non-causal `previous_3` prototype | No | **`ARCHIVE`** | High | Never produced an output; replaced by `54_` causal temporal deltas & rates |
| `10_growth_health_score.py` | 7,418 B | 4-factor heuristic VHI+CWSI+Dep health card (`growth_health_scores.csv` `[MISSING]`) | None | Extended by `12_crop_growth_index_final.py` (6-factor) | Useful VHI methodology docstring | No | **`ARCHIVE`** | High | Neither produced on-disk outputs; supersede both with `MRBT-WSI`/`CSA-ISI` |
| `11_fetch_new_sources.py` | 10,063 B | Fetches OpenLandMap (`0cm`), S1 monthly VV, and broken/unwritten S2 LAI | Outputs `openlandmap_soil.csv` & `s1_monthly` consumed by `12_`, `16_`, `24_` | S1 superseded by `02d_`; S2 LAI fixed in `17_` | **ONLY producer of `openlandmap_soil.csv`!** | Loses OpenLandMap extraction provenance if deleted! | **`ARCHIVE`** *(after extracting OLM helper)* | High | Preserve/extract OpenLandMap logic first before retiring `11_` |
| `02b_fetch_satellite.py` | 5,657 B | QA60 monthly S2 NDVI/NDWI | Active dependency of `02c_`, `15_`, `16_`, `22_`, `26_` | Cleaner `s2cloudless` in `14_` & `28_` | Current upstream feed for `master_daily.csv` | **YES** (breaks `02c_` rebuild!) | **`KEEP`** *(until unified `Stage 1A` replaces `02c_`)* | High | Oldest active dependency in early pipeline |
| `SmartCane_Camera/src/{camera_manager,capture_service,light_checker}.py` | ~11.3 KB total | Sept 9 prototype camera service | Unit tests in `SmartCane_Camera/src/test_*.py` | Evolved into `WeatherStation/` (adds SQLite + ESP32 + Google Sync) | **`WeatherStation/` lacks unit tests!** | Breaks only standalone `SmartCane_Camera` demo | **`ARCHIVE`** *(port tests to `WeatherStation` first!)* | Medium-High | Retain unit tests by moving `test_*.py` into `WeatherStation/tests/` |

---

## C. Unused, One-Off Debug, or Orphaned Scripts

| Relative Path | Size | Purpose | Referenced By | Output Reproduced Elsewhere | Unique Info | Breaks Anything if Deleted | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `47b_disha_chirps_single_test.py` | 2,342 B | Single-scene CHIRPS debug printout | None | Covered in `47_` | Stdout test only | No | **`SAFE-TO-DELETE`** | High | Ad-hoc GEE sanity script |
| `47c_disha_chirps_pixel_test.py` | 3,530 B | Single-pixel CHIRPS debug printout | None | Covered in `47_` | Stdout test only | No | **`SAFE-TO-DELETE`** | High | Ad-hoc GEE sanity script |
| `51a_disha_smap_single_test.py` | 2,641 B | Single-timestamp SMAP GEE printout | None | Covered in `52_` | Stdout test only | No | **`SAFE-TO-DELETE`** | High | Ad-hoc GEE sanity script |
| `SmartCane_Camera/{brio_4k_test,camera_diagnostic,camera_test,device_list}.py` | ~8.8 KB total | Benchtop webcam diagnostics | None | Functionality merged into `WeatherStation/camera_manager.py` | Hardware probe notes | No | **`ARCHIVE`** *(move to `hardware/diagnostics/` or delete)* | Medium | Helpful hardware bring-up scripts if debugging new BRIO units |
| `disha_proxy_feature_test.py` | 10,208 B | Early GroupKFold proxy ablation (`disha_proxy_feature_test_v2.csv` is 2 B empty!) | None | Superseded by `26_` & `35_`–`43_` | Early feature exploration | No | **`ARCHIVE`** | High | Broken 2-byte output; surpassed by nested benchmarks |
| `disha_gdd_qc.py` | 3,836 B | One-time missingness audit of `state_gdd_accumulated` | Led to `34_` | Summary in `disha_gdd_qc.csv` | Diagnostic check | No | **`ARCHIVE`** | Medium-High | Retain under `scripts/diagnostics/` |
| `02e_fetch_landsat_optical.py`, `02f_extract_terrain.py`, `05_fetch_weather_forecast.py` | 12.9 KB total | Unexecuted fetchers for Landsat OLI, Copernicus DEM 30 m, Open-Meteo 16-d forecast | None yet | **NO** — unique unextracted signals! | **YES** (critical missing optical/DEM/forecast logic!) | Loses ready-to-run extractors! | **`KEEP`** | High | Integrate directly into Stage 1B / Stage 1F! |
| `04a_build_ml_dataset.py`, `09_growth_predictions_export.py`, `55_disha_temporal_ablation.py` | 27.2 KB total | Unexecuted dataset/ablation/export scripts | None yet | Partly | Yes (`55_` tests causal `54_` temporal history) | No | **`KEEP`** / **`REVIEW`** | High | Run/adapt `55_`; keep `04a_`/`09_` in legacy archive once Stage 4 exists |

---

## D. Empty Files, Lock Files & Empty Directories

| Relative Path | Size | Purpose | Referenced By | Output Reproduced Elsewhere | Unique Info | Breaks Anything if Deleted | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `46_disha_target_dependency_audit.py` | 0 B | Empty placeholder script | None | — | None | No | **`SAFE-TO-DELETE`** | High | Zero-byte stub |
| `SmartCane_Camera/src/main.py` | 0 B | Empty placeholder entry file | None | — | None | No | **`SAFE-TO-DELETE`** | High | Zero-byte stub |
| `new-2020 - Copy/Nagaral.shp.DESKTOP-EOUTUUC.10716.164.sr.lock` | 0 B | Stale GIS desktop lock file | ArcGIS/QGIS temporary runtime | N/A | Machine hostname lock metadata | No | **`SAFE-TO-DELETE`** | High | Transient Windows GIS lock artifact (already gitignored) |
| `data/processed/disha_proxy_feature_test_v2.csv` | 2 B | Empty failed CSV (`0` rows, `[]` cols) | None | See `disha_proxy_feature_test.csv` | None | No | **`SAFE-TO-DELETE`** | High | Corrupted/empty run artifact |
| `data/processed/soilgrids_wcs/` | 0 B (empty dir) | Empty scratch folder for `02a_` WCS downloads | `02a_fetch_weather_soil.py` recreates via `os.makedirs` | N/A | None | No | **`SAFE-TO-DELETE`** | High | Auto-created on demand |
| `SmartCane/.gradle/9.6.1/{gc.properties,expanded,vcsMetadata}` & `SmartCane/.gradle/vcs-1/gc.properties` | 0 B | Local Gradle daemon cache files/dirs | Android Studio/Gradle runtime | Regenerated on build | None | No | **`SAFE-TO-DELETE`** | High | Standard build cache |

---

## E. Superseded Intermediate & Legacy Datasets

> **CRITICAL PROTECTION NOTE:** Do **NOT** delete `weather_daily.csv` (NASA POWER), `ndvi_ndwi_monthly.csv` (monthly QA60 S2), `sentinel1_plot_weekly.csv`, `landsat_lst_observations.csv`, `Farm_Weather_2024.csv`, or `Farm_Features_Final.csv` — they represent distinct products, resolutions, or external extractions without alternate raw backups in this repo!

| Relative Path | Size | Purpose | Referenced By | Reproduced Elsewhere | Unique Info | Breaks Anything if Deleted | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `data/processed/crop_cycles_inferred.csv` (`45.7 KB`), `_v2.csv` (`32.0 KB`), `_v3.csv` (`48.2 KB`) | 125.9 KB total | Earlier crop-cycle heuristics | **None** | Superseded by `crop_cycles_inferred_v4.csv` (`05b`) | Historical heuristics (no producer script remains) | No | **`ARCHIVE`** *(then safe to prune after confirming v4)* | High | Three orphaned pre-v4 iterations of `05b` |
| `data/processed/planting_dates_inferred.csv` | 105.2 KB (560 rows) | Early planting-date guesser prior to sequential cycles | **None** | Superseded by `crop_cycles_inferred_v4.csv` | Old confidence columns | No | **`ARCHIVE`** | High | Replaced by `05b` sequential ratoon-aware cycles |
| `data/processed/soil_properties_rest_backup.csv` | 186 B (1 row) | Partial REST test backup from `02a_` | Backup target inside `02a_` | Full 80-plot table in `soil_properties.csv` | None (1 incomplete row) | No | **`SAFE-TO-DELETE`** | High | Incomplete 1-row pre-WCS test artifact |
| `data/processed/sentinel1_soil_moisture_monthly.csv` | 282.8 KB (6,560 rows) | Monthly S1 VV median from `11_` | `12_`, `16_`, `24_` | Richer weekly VV+VH+orbit data in `sentinel1_plot_weekly.csv` | Monthly aggregation only | Breaks `12_`/`16_`/`24_` if run | **`ARCHIVE`** | Medium-High | Retain only while `24_` legacy scripts remain unarchived |
| `data/processed/disha_s1_thermal_aligned.csv` | 2.35 MB (2,294×88) | First S1 alignment (`25_`) missing true 7d/28d lags | `26_disha_feature_ablation_v2.py` | Superseded by `disha_s1_thermal_aligned_final.csv` (`27_`) | None | Breaks `26_` unless updated | **`ARCHIVE`** | High | Replaced by `27_` fixed lag table |
| `data/processed/disha_feature_universe.csv` | 2.69 MB (2,294×98) | **Contains non-causal lookahead normalization** (`33_`) | `34_`–`40_`, `42_`, `43_`, `44_`, `disha_gdd_qc` | Causal superset in `disha_feature_universe_causal.csv` (`44_`) | Archive baseline comparison (`35_`–`43_`) | **YES** (breaks `35_`–`44_`!) | **`ARCHIVE`** *(keep in DVC/legacy; NEVER delete until causal scripts finalized)* | High | Upstream input for `44_` itself! |
| `data/processed/disha_proxy_feature_{test,importance}.csv` | 1,009 B | Early proxy benchmark tables (script replaced by `_v2` & `26_`) | None | Superseded by `26_`/`35_` | Old experiment numbers | No | **`ARCHIVE`** | High | Legacy experiment log |
| `Farm_Weather_2024.csv` | 219.36 MB (702,720 rows) | 2024 hourly farm weather (ERA5-Land-like vars, missing producer script) | None | Open-Meteo `thermal_weather/` covers 2019–2025 villages | Unique hourly `SoilTemperature`/`SoilMoisture`/`Wind_U/V` across 80 centroids! | No script breaks | **`REVIEW`** / **`KEEP` (in DVC, NOT raw Git)** | Medium | Verify provenance with team before keeping vs regenerating cleanly from ERA5-Land |
| `Farm_Features_Final.csv` | 25.0 KB (80 rows) | Static snapshot of `SAVI/GNDVI/NDMI/MSAVI/BSI/NDRE/DEM` | None | Will be cleanly reproduced by `Stage 1A` + `02f_` with full dates! | Contains undated snapshot only | No | **`REVIEW` -> `ARCHIVE`** | High | Missing date/sensor provenance; replace with timestamped Stage 1 extraction |

---

## F. Multiple Versions / Collisions of Boundaries & Reference Catalogs

| Relative Path | Size | Purpose | Issue / Overlap | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `new-2020 - Copy/` (`Bisnal`, `kesarkoppa`, `Nagaral` `.shp` et al.) vs `KIAAR_Cleaned_Farm_Boundaries/` vs `data/processed/plots_master.*` vs `SmartCane/app/src/main/assets/{KIAAR_Cleaned_Farm_Boundaries.geojson,Farm_CC_Mapping.csv}` | ~150 KB combined | Plot geometries & official CC mapping | `new-2020 - Copy` (81 rows), `KIAAR_Cleaned_Farm_Boundaries` (80 features / 79 unique IDs; duplicate `NH4` + `7_..._NEW`), `plots_master.gpkg` (80 rows / duplicate `BE8` across `bisnal_008` `0.088 ha` & `bisnal_009` `0.328 ha`). | **`KEEP` & `REVIEW`** | High | **Requires human/KIAAR sign-off** to merge cleanly into ONE `data/canonical/kiaar_plots_v2.gpkg` before touching originals! |
| `KIAAR_Master_Dataset_Catalog 2.xlsx` & `all_data_sources_master (1) (1).xlsx` | 48.0 KB total | Earlier chat-history Excel source/QA workbooks | Partially stale (`05_`/`08_`/`11_` marked "not run"; `real_farm_master.csv` missing); valuable institutional QA notes (`BE8`, Open-Meteo v2 log, Farm CC table) | **`ARCHIVE`** *(move to `docs/legacy_catalogs/`)* | High | Superseded cleanly by `docs/research/` CSVs & MDs once review complete |

---

## G. Redundant / Disconnected Application Artifacts

| Relative Path | Size | Purpose | Referenced By | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SmartCane/flutter_app/` vs `SmartCane/app/` (Android Kotlin/Compose) | ~120 KB code | **Two separate mobile UIs** inside `SmartCane/` | Kotlin connects to `cesium_view.html`; Flutter calls FastAPI `/farms`, `/predict`, `/dashboard` | **`REVIEW`** | High | Owner must decide whether Android Kotlin (`app/`) or Flutter (`flutter_app/`) is the target client before archiving the other |
| `SmartCane/.artifacts/` | 3.7 KB | Saved coding-agent markdown walkthroughs inside `SmartCane/` | None | **`ARCHIVE`** or **`SAFE-TO-DELETE`** | High | Superseded IDE/agent planning artifacts |
| `SmartCane/backend/v4_sample_252k_rows.csv.gz` & `backend/ml/*.joblib` | 77.55 MB total | Compressed **synthetic** demo data + 5 Decision Trees (`sklearn 1.8.0` mismatch vs `requirements.txt` `1.5.0`) | `SmartCane/backend/seed_data.py` & `ml_inference.py` | **`REVIEW`** *(remove from Git tracking -> DVC / rebuild against KIAAR real pipeline)* | High | Synthetic replay dataset exceeding GitHub's 50 MB warning limit |
| `Smart-Cane-Backend-/` | ~1.5 MB + `.git` | Standalone Jan-2023 synthetic single-node (`NODE_SC_01`) backend prototype | None from root or `SmartCane/` | **`ARCHIVE`** *(keep separate or move to `archive/smartcane_v1_backend/`)* | Medium-High | Independent historical prototype; rules superseded by FAO-56 + proposed `CSA-ISI` |
| `WeatherStation/captures/` (`20.2 MB`, 19 `.jpg`), `WeatherStation/logs/` (`1.25 MB`), `SmartCane_Camera/captures/` + `test_captures/` (`~11 MB`) | ~32.5 MB total | Hardware camera capture images & operational log files | Local runtime (`smartcane.db`) | **`KEEP captures in DVC / ARCHIVE` & gitignore `logs/`** | High | Runtime telemetry/media should NEVER be stored in raw Git commits |

---

## H. Nested Independent Git Repositories

| Relative Path | Size | Details | Recommended Action | Reason |
| :--- | :--- | :--- | :--- | :--- |
| `SmartCane/.git` | 190.4 MB (`181.52 MiB` pack, `12,446` objects) | Multiple branches (`Samya`, `master`), remotes (`Manas`, `Samidha`, `Samya`), 8 commits; **contains hardcoded `CESIUM_TOKEN` in committed `cesium_view.html` & `77.4 MB` `.csv.gz` in history!** | **`REVIEW` -> Scrub secret + strip binary blob, then import history into monorepo OR split standalone remote** | Currently prevents root Git from tracking `SmartCane/`; giant pack makes pushing root repo fail/bloat unless cleaned! |
| `Smart-Cane-Backend-/.git` | 384 KB (`362.4 KiB` pack, `69` objects) | Branch `main`, 1 commit (`5e74b42`); **tracks `__pycache__/*.pyc` bytecode!** | **`REVIEW` -> Clean `.pyc` or preserve via filtered `git subtree` into `archive/`** | Preserves commit attribution cleanly while fixing broken submodule state |

---

## I. Virtual Environments, Caches & OS Junk (`~1.07 GB` Non-Source Footprint)

| Relative Path | File Count / Size | Git Status | Action | Confidence | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `.venv/`, `WeatherStation/.venv/`, `SmartCane_Camera/.venv/` | 23,509 files / `1,146.6 MB` (`1.07 GB`) | Ignored by root `.gitignore` | **`SAFE-TO-DELETE` (rebuild on demand from pinned lockfiles) — KEEP ignored** | High | Never commit virtualenvs; note `.venv/` lacks `rasterio` & `matplotlib` needed by `02a_`/`03e_` |
| All `__pycache__/` dirs (`*.pyc`), `SmartCane/.gradle/`, `SmartCane/.idea/`, root `desktop.ini` | ~70+ files / ~200 KB | Ignored by `.gitignore` (except `__pycache__` inside `Smart-Cane-Backend-/.git`!) | **`SAFE-TO-DELETE` caches** | High | Ephemeral build/IDE artifacts |
