# Repository Security, Git Hygiene & Target Structure Proposal

**Audit Scope:** Credentials, tokens, nested Git repositories, large-file hosting limits, virtual environments/caches, Git LFS/DVC suitability, and a non-destructive target architecture preserving useful Git history.  
**Constraint Check:** Zero secrets were modified, exposed in output, staged, committed, or pushed during this audit.

---

## 1. Security & Credential Audit (Zero Secrets Exposed)

Four verified security exposures remain on disk or inside nested Git history and **MUST** be remediated before creating or pushing to any remote Git host (GitHub/GitLab/Bitbucket):

| Severity | Location | Exact Issue Verified | Current Git Exposure Status | Required Remediation Steps |
| :--- | :--- | :--- | :--- | :--- |
| **CRITICAL** | [`SmartCane/app/src/main/assets/cesium_view.html`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/app/src/main/assets/cesium_view.html) (line 18) | Hardcoded 268-character JWT-style `CESIUM_TOKEN` embedded in HTML asset | **ALREADY COMMITTED** inside nested `SmartCane/.git` commit history! | 1. **Revoke & rotate** the token immediately in Cesium Ion.<br>2. Inject token at build/runtime via `BuildConfig` / Android `local.properties` or backend endpoint.<br>3. Scrub token string from `SmartCane/.git` using `git filter-repo` before any subtree import or push. |
| **CRITICAL** | [`WeatherStation/config.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/config.py) (line 33+) | Hardcoded `GOOGLE_WEB_APP_SECRET`, Apps Script Web App URL, Google Sheet ID, & static ESP32 LAN IP | Ignored only? **CHECK:** Currently `.py` is NOT gitignored — **would be tracked if staged!** | 1. Rotate the Apps Script Web App secret.<br>2. Move values to `WeatherStation/.env` (gitignored) loaded via `python-dotenv` / `os.environ`, keeping a sanitized `config.example.py` in Git.<br>3. Keep existing `config.py` ignored or scrubbed prior to first commit. |
| **HIGH** | [`WeatherStation/credentials.json`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/credentials.json) (2,360 B) & [`WeatherStation/token.json`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/WeatherStation/token.json) (774 B) | Google OAuth client secrets & live refresh/access tokens | Correctly ignored by root [`.gitignore`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/.gitignore) | Keep permanently out of Git; store securely on device or password manager; add `**/credentials.json`, `**/token*.json` rules cleanly across subdirs. |
| **MEDIUM** | [`SmartCane/backend/database.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/backend/database.py) & [`SmartCane/README.md`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/README.md) | Hardcoded local PostgreSQL DSN credentials (`postgres` DB URI) | Tracked inside `SmartCane/.git` | Replace default inline fallback URI with required `os.environ["DATABASE_URL"]` + `.env.example` template; update `SmartCane/README.md` before any public push. |
| **HYGIENE** | `Smart-Cane-Backend-/.git` (commit `5e74b42`) | Compiled Python bytecode `__pycache__/*.pyc` committed inside nested repo | Tracked in `Smart-Cane-Backend-/.git` | Strip `__pycache__` via `git filter-repo --path-glob '*__pycache__*' --invert-paths` before importing history. |

---

## 2. File Size Audit & Git LFS vs. DVC Decision

Standard Git hosts warn at **50 MB** and strictly reject commits containing blobs **>=100 MB** (`GitHub` hard push block). Several core assets exceed or approach these thresholds:

| Relative Path | Size | Type | Exceeds 50 MB / 100 MB? | Recommended Versioning Tool | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`Farm_Weather_2024.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/Farm_Weather_2024.csv) | **219.36 MB** | Hourly farm weather (702k rows) | **YES (>100 MB HARD BLOCK)** | **DVC** (or exclude after ERA5 provenance check) | Unsuitable for ordinary Git; changes rarely |
| [`data/processed/master_daily.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/data/processed/master_daily.csv) | **137.33 MB** | Daily panel (204k × 94) | **YES (>100 MB HARD BLOCK)** | **DVC** (reproducible pipeline output -> `.parquet`) | Rebuilt deterministically from upstream inputs; shouldn't bloat `.git` pack |
| [`SmartCane/backend/v4_sample_252k_rows.csv.gz`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/backend/v4_sample_252k_rows.csv.gz) | **77.44 MB** | Synthetic backend seed data | **YES (>50 MB WARNING)** | **DVC** (or exclude from Git) | Binary gzip archive inside `SmartCane` |
| [`SmartCane/.git`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/.git) pack (`181.52 MiB`) | **181.52 MiB** | Nested Git pack (includes `.csv.gz`!) | **YES (>100 MB)** | **Rewrite history via `git filter-repo`** | Scrub `.csv.gz`, `.webp`/`.gradle` bloat, & `CESIUM_TOKEN` before merging! |
| `data/processed/disha_s2_scene_level.csv` | **17.00 MB** | 89k S2 scene obs | Under 50 MB, still large CSV | **DVC** | Derived extraction table (`Parquet` shrinks ~5x!) |
| `WeatherStation/captures/*.jpg`, `SmartCane_Camera/*.jpg` & `.png` | **~31.2 MB** combined | Binary hardware camera frames | Aggregate >30 MB | **DVC** (track `captures/` pointer files) or cloud Drive storage | Binary photos grow monotonically and pollute Git history |
| `data/processed/disha_*.csv` (`1–8 MB` tables: `sentinel1_plot_weekly`, `disha_sentinel1_weekly_enhanced`, `disha_full_feature_benchmark_predictions`, `disha_weekly_spectral_anomalies`, `disha_feature_universe*`) | **~25 MB** combined | Derived multi-sensor tables | No, but churn fast during tuning | **DVC** pipeline outputs (gitignored in Git, hashed in `dvc.lock`) | Prevents every feature rebuild or CV experiment from inflating Git history |
| Boundaries (`new-2020 - Copy/`, `KIAAR_Cleaned_Farm_Boundaries/`, `plots_master.gpkg`), configs, `plots_summary.csv` (`7 KB`), manifest JSONs, `*.py`, `*.md` | **<1 MB each** | Small canonical metadata, geometry & source code | No | **Ordinary Git** | Essential lightweight research definitions and reproducible code |

### Recommendation: **DVC + Ordinary Git** *(Preferred over Git LFS)*
1. **Why DVC fits KIAAR better than Git LFS:**
   - GitHub Free accounts provide only **1–10 GB** free Git LFS bandwidth/storage quotas and bill per pack once large CSVs (`219 MB + 137 MB + derived experiments`) are modified repeatedly across team runs.
   - **DVC** pairs natively with **free Google Drive / GCS / S3 / institutional storage** (KIAAR already uses Google Cloud / Earth Engine project `utopian-bonito-467617-p4` + Google Drive in `WeatherStation/`!), supports **`.dvc` pointers committed in Git** (`tiny YAML`), AND provides reproducible DAG pipeline tracking (`dvc.yaml`) mapping `raw -> extracted -> causal_indices -> model`!
   - Switching derived datasets from `.csv` to **Apache Parquet** cuts `master_daily.csv` (`137 MB`) and `disha_s2_scene_level.csv` (`17 MB`) by roughly **70–85%** automatically.

---

## 3. Resolving Nested Git Repositories (History-Preserving Plan)

Having nested `.git` directories inside [`SmartCane/`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/SmartCane/) and [`Smart-Cane-Backend-/`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/Smart-Cane-Backend-/) causes root Git to treat both folders as un-expanded **gitlinks** with no remote URLs (`broken submodule` hazard if cloned later).

### Recommended Option A (Clean Monorepo with Preserved History — Recommended for Small Research Team)
1. **Back up** the entire `KIAAR/` folder untouched before any Git operation.
2. In isolated temporary clones of `SmartCane` and `Smart-Cane-Backend-`:
   - Rotate `CESIUM_TOKEN` and DB passwords first; then run `git filter-repo --replace-text expressions.txt` to redact `CESIUM_TOKEN`, and `--path backend/v4_sample_252k_rows.csv.gz --invert-paths` to shrink `SmartCane` from `181.5 MiB` down to `<15 MiB`.
   - In `Smart-Cane-Backend-`, run `git filter-repo --path-glob '*__pycache__*' --invert-paths` to strip committed `.pyc` bytecode from commit `5e74b42`.
3. Import cleaned histories cleanly into the root `main` repository using **`git subtree add --prefix=apps/smartcane <cleaned-local-clone> master`** and **`git subtree add --prefix=archive/smartcane_backend_v1 <cleaned-local-clone> main`**, then remove the nested `.git` folders once verified.
   - *Result:* Full author/commit attribution (`Manas`, `Samidha`, `Samya`) is preserved inside root `main` history, secrets/large binaries are gone, and collaborators get everything in one `git clone` + `dvc pull`.

### Alternative Option B (Polyrepo Separation)
- Push `SmartCane` and `Smart-Cane-Backend-` to separate dedicated remotes (after secret scrubbing!) and ignore/unlink them from the research monorepo (linking them only via clean REST API contracts).

---

## 4. Proposed Target Repository Structure *(Future Reorganization Blueprint — Not Applied Now)*

When ready to execute cleanup and pipeline refactoring after owner approval of [`CLEANUP_CANDIDATES.md`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/maintenance/CLEANUP_CANDIDATES.md), reorganize cleanly from flat root scripts into modular packages:

```text
KIAAR/
├── .gitignore                      # Ignores .venv, caches, secrets (.env/credentials/token), large raw/DVC artifacts
├── .dvc/ & dvc.yaml                # DVC tracking for >5 MB datasets, telemetry captures, & trained models
├── pyproject.toml                  # Single reproducible Python env (pandas, geopandas, rasterio, ee, sklearn, shap)
├── README.md
│
├── config/
│   ├── data_sources.yaml           # GEE asset IDs, Open-Meteo, AppEEARS, Bhoonidhi endpoints
│   └── config.example.yaml         # Parameter defaults (soil depths, causal burn-in, CWSI bounds)
│
├── data/                           # Data tiers (DVC-tracked except small canonical schemas)
│   ├── raw/                        # Immutable GIS shapefiles (new-2020 - Copy, KIAAR_Cleaned_Farm_Boundaries)
│   ├── canonical/                  # Single signed-off plots_v2.gpkg (full + interior) + Farm_CC_Mapping.csv
│   ├── extracted/                  # Native-cadence Parquet per sensor (S2, S1, Landsat, ECOSTRESS, ERA5, CHIRPSv3)
│   ├── features/                   # Causal normalized features, STSRPI, MRBT-WSI, CSA-ISI (no lookahead!)
│   ├── ground_truth/               # Future planting/ratoon register, stage surveys, TDR moisture, irrig logs, yield
│   └── legacy_processed/           # Archived outputs from 01_-55_ (read-only until new pipeline validated)
│
├── src/kiaar/                      # Clean Python package replacing numbered root scripts
│   ├── boundaries/                 # Geometry validation & interior buffers (replaces 01_)
│   ├── ingest/                     # Modular extractors (S2, S1 linear, Landsat+02e, ECOSTRESS, CHIRPSv3, DEM, WeatherStation)
│   ├── indices/                    # Published & custom causal index math (OPTRAM, TVDI, STSRPI, MRBT-WSI, CSA-ISI)
│   ├── water_balance/              # Calibrated FAO-56 / dynamic Kc digital twin
│   ├── validation/                 # Spatial-block & forward-year CV, VIF, SHAP, calibration, ground-truth checks
│   └── legacy_scripts/             # Archived 01_-55_ numbered scripts moved out of root during refactor
│
├── apps/                           # Hardware & farmer-facing components (decoupled from research notebooks/scripts)
│   ├── weather_station/            # Unified WeatherStation + ported unit tests from SmartCane_Camera
│   ├── smartcane_api/              # FastAPI serving real validated KIAAR pipeline models (with matching sklearn env)
│   └── smartcane_mobile/           # Chosen UI client (Kotlin OR Flutter after owner selection)
│
├── docs/
│   ├── research/                   # Audit, Index Catalog, External Sources, Custom Indices, Architecture, Validation
│   ├── maintenance/                # Cleanup Registry, Repo Structure Proposal
│   └── legacy_catalogs/            # Archived historical .xlsx workbooks
│
└── tests/                          # Unit tests for spectral math (zero-div guards, causality checks), water balance, & camera
```

---

## 5. Recommended `.gitignore` Improvements *(Before Any Future Commit)*

1. Ensure `WeatherStation/config.py` (until refactored to `.env`) is listed explicitly in `.gitignore`, alongside `**/.env`, `**/.env.*`, `**/credentials.json`, `**/token*.json`.
2. Ignore `WeatherStation/smartcane.db`, `WeatherStation/captures/`, `SmartCane_Camera/captures/`, `SmartCane_Camera/test_captures/`, `*.sr.lock`, and `desktop.ini`.
3. Track `data/canonical/plots_summary.csv`, `data/canonical/Farm_CC_Mapping.csv`, configs, and `docs/research/*.csv` in ordinary Git while handing `Farm_Weather_2024.csv`, `master_daily.*`, `*.parquet`, `*.csv.gz`, and trained `*.joblib` weights to **DVC**.
