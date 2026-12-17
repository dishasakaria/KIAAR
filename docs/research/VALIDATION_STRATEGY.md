# Scientific Validation Strategy & Ground-Truth Acquisition Plan

**Critical Principle:** Models trained and evaluated purely against the FAO-56 simulated water balance (`depletion_mm` from [`03d_water_balance.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/03d_water_balance.py)) validate **simulation emulation**, NOT real-world soil moisture, plant stress, crop phenology, or irrigation accuracy. Every metric reported in this project must separate **Proxy Simulation Results** from **Independent Field Validation**.

---

## 1. Why Existing Model Validation Is Insufficient (`35_`–`55_`)

1. **Circular Simulated Target:** Currently, scripts `35_`–`55_` train tree ensembles (`RF`, `ExtraTrees`, `HistGBR`) to predict `master_daily.csv::depletion_mm`. Yet `depletion_mm` itself was computed deterministically from NASA POWER weather + monthly Sentinel-2 NDVI (`Kc`) + SoilGrids Saxton-Rawls (`theta_fc/wp`) + synthetic auto-irrigation resets whenever `depletion > 0.60 * TAW`. Predicting `depletion_mm` from rolling weather + S2/Landsat features learns to approximate an uncalibrated mathematical script rather than actual field soil water dynamics.
2. **Spatial Pseudoreplication Over Coarse Grids:** With `Weather` (~9–55 km) and `SMAP/CHIRPS` (~5–9 km) shared across dozens of neighboring plots, cross-validation across plots within the same village (`04a_` vs `35_`–`39_`) tests spatial memorization unless whole villages and years are separated properly.
3. **Unvalidated Phenology & Health Indices:** Rule-based growth stage cutoffs (`<36d, <101d, <271d` in [`07_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/07_growth_stage_model.py)), empirical `LAI = 3.618*EVI - 0.118` ([`17_`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/17_disha_s2_lai_fixed.py)), VPD `cwsi_relative` (`08_`), and composite health scores (`10_`, `12_`) have zero field ground-truth calibration curves.

---

## 2. Three-Tier Validation Hierarchy

| Validation Tier | Data Required | What It Can Prove | Permissible Claim |
| :--- | :--- | :--- | :--- |
| **Tier 1: Signal & Cross-Sensor Physical Consistency** | Multi-sensor EO tables (`S2`, `S1`, `Landsat`, `ECOSTRESS`, `EMIT`, `LISS-4`, `WeatherStation`) | Do indicators agree physically across independent sensors (e.g., S2 `NDMI` vs `EMIT WBI`, S2 `LST/CWSI` vs `ECOSTRESS ESI`, `ERA5` rain vs `WeatherStation` & `KSNDMC`, S1 `VV/RVI4S1` drying after dry spells)? Small-plot border stability (`full` vs `-5m interior`) | **"Physically coherent multi-sensor signal"** (Cannot claim yield or exact irrigation accuracy) |
| **Tier 2: Digital-Twin / Process-Model Ablation (`Currently Active Baseline`)** | Extracted EO + FAO-56 / calibrated AquaCrop proxy (`depletion_mm` / synthetic ET) | Which causal features contain information beyond weather (e.g., S2 Red-Edge, SAR, SWIR, thermal stress percentiles under strict forward-year causal folds) | **"Feature informativeness vs biophysical model proxy"** (Explicitly state proxy target; never present as field truth!) |
| **Tier 3: Independent Real-World Ground-Truth Validation (`Mandatory Deployment Gate`)** | KIAAR plot management logs + field stages + in-situ soil moisture + plant physiology + harvest yield/Brix | True out-of-sample crop stage accuracy, volumetric moisture / leaf stress sensitivity, yield response, & net irrigation water savings (`kg sucrose / m³`) | **"Field-validated precision agriculture advisory"** |

---

## 3. Evaluation Designs by Problem Task (All 5 Scopes)

### 3.1 Individual & Candidate Index Evaluation
Before entering any composite score or ML model, every individual index in [`MASTER_INDEX_CATALOG.csv`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/docs/research/MASTER_INDEX_CATALOG.csv) is scored on:
1. **Dynamic Range & High-Biomass Saturation Index:** Measure variance & mutual information across `GDD > 2000 °C·d` (Grand Growth) relative to baseline `NDVI` (confirming `IRECI`, `S2REP`, `kNDVI`, `NIRv`, and linear `RVI4S1` avoid `NDVI` ceiling flattening).
2. **Plot-Size Stability Test:** Stratify KIAAR polygons into tiny (`<0.20 ha`, $n \approx 18$), medium (`0.20–0.60 ha`), and large (`>0.80 ha`), and compare `geom_full` vs `geom_interior` (`-5 m` eroded) correlation to quantify 20 m (`RE/SWIR`), 30 m (`Landsat/HLS`), and 100 m (`TIR`) edge bleed!
3. **Monsoon & Cloud Continuity Rate:** Fraction of biweekly crop-cycle windows having valid usable quality (`usable_plot_area_fraction >= 0.25`) between June and September.
4. **Cross-Sensor Physical Anchoring:** Pair clear-sky snapshots with independent higher-fidelity references (`EMIT` narrowband `WBI/PRI/NDNI`, `ECOSTRESS 70 m ESI`, `LISS-4 5.8 m NDVI`, and `WeatherStation` ESP32 rainfall/`T`/`RH`).

### 3.2 Custom Research Index Validation (`STSRPI`, `MRBT-WSI`, `CSA-ISI`)
1. **Strict Incremental Gain Tests (Diebold-Mariano / Paired Plot-Block Bootstrap):**
   - `STSRPI` vs `[07_ day rules, NDVI+GDD only, IRECI only, RVI4S1 only]` -> require positive statistically significant (`p < 0.05` across plot blocks) improvement in **stage Macro-F1**, **ratoon/planting onset MAE (days)**, and **monsoon continuity**.
   - `MRBT-WSI` vs `[CWSI alone, NDMI alone, OPTRAM alone, S1 VV Z-score alone, 10_/12_ unweighted composites]` -> require higher Spearman correlation with root-zone moisture / pre-dawn leaf water potential and superior PR-AUC under **both** clear and cloud-obscured windows.
   - `CSA-ISI` vs `[static MAD=0.60, stage-blind RF depletion P75 alert, single thermal CWSI > 0.5]` -> test irrigation-event prediction (`F1`, `Brier score`) and **stage-specific error cost** (e.g., penalize over-irrigation false positives during Maturity and missed stress false negatives during Grand Growth!).

### 3.3 Crop-Stage Classification Metrics
- **Metrics:** Macro-F1, Balanced Accuracy, Weighted Cohen's Kappa (respecting ordinal progression Germination -> Tillering -> Grand Growth -> Maturity), transition boundary MAE ($\pm\text{days}$ from true transition), and **cost-weighted confusion matrix** (distinguishing adjacent-day transition tolerance $\pm 7\text{ d}$ from severe stage flips like misclassifying Maturity as Germination).
- **Plant vs Ratoon Stratification:** Report metrics separately for **Plant Cane** vs **Ratoon Cane** because ratoon canopy closes much faster after cut-back.

### 3.4 Water-Stress Detection & Advisory Decision Metrics
- **Continuous Stress Regression:** `RMSE`, `MAE`, Bias (m³/m³ soil moisture or MPa leaf water potential or mm deficit), evaluated **overall AND per growth stage**.
- **Binary / Tiered Irrigation Trigger:** Precision, Recall, **PR-AUC** (preferred over ROC-AUC under rare stress class imbalance), Matthews Correlation Coefficient (`MCC`), Expected Calibration Error (`ECE`) + Reliability Diagrams, and **Operational Lead-Time Accuracy** ($\pm 1\text{–}3\text{ d}$ around logged irrigation starts or wilting onset).

---

## 4. Data Splitting Schemes (Preventing Spatial & Temporal Leakage)

Random row-level k-fold splitting is **strictly forbidden** because consecutive observations of the same plot and regional village weather days are strongly autocorrelated. Every validation run must report all three complementary splits:

1. **Plot-Grouped & Spatial-Block Cross-Validation (`GroupKFold(groups=plot_id)` & `Leave-One-Village-Out`):**
   - `GroupKFold(5)` by `plot_id` (extending `37_`–`39_`): ensures no plot's time series appears in both train and test.
   - **Important Spatial-Correlation Caveat:** Because plots inside the same village sit inside the same `9 km ERA5` / `5 km CHIRPS` / `1 km TIR` halo, plot-grouped CV within villages can still leak regional weather signatures! Supplement with **`Leave-One-Village-Out` (3-fold: Bisnal, Kesarkoppa, Nagaral)** specifically when testing soil/topographic/EO transferability (while verifying class/year balance across villages).
2. **Forward-Year Expanding-Window Temporal Validation (`41_` Causal Protocol Extended):**
   - Train strictly on years $\le T-1$ (`e.g., 2019..2022`), tune hyperparameters using temporal inner folds ($\le T-2$ train -> $T-1$ val) or nested causal CV, freeze causal scalers/envelopes strictly prior to $T$, and test on unseen future year $T$ (`2023`, `2024`, `2025`, `2026+`).
   - Captures real inter-annual monsoon anomalies (drought years vs flood years) and covariate drift identified by [`42_disha_temporal_drift_audit.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/42_disha_temporal_drift_audit.py).
3. **Leave-One-Season / Leave-One-Cohort-Out Validation:**
   - Group cycles by full agronomic season / planting cohort (`2019-20`, `2020-21`, ..., `2024-25` Adsali/Suru/Pre-seasonal & Ratoon cycles). Guarantees that early-season observations from a test cycle are never trained on late-season outcomes of that same crop cycle when predicting end-of-cycle stress or harvest readiness.

---

## 5. Multicollinearity, Ablation, Explainability & Uncertainty Protocol

1. **Multicollinearity Screening (Mandatory Before Linear/GAM/Interpretation Models):**
   - Compute Spearman rank correlation matrix and Variance Inflation Factors (`VIF`).
   - Documented known collinear traps in current KIAAR tables that must be pruned or grouped:
     - `EX_NDWI_MCFEETERS == -CAND_S2_GNDVI` identically!
     - `EX_LAI_BOEGH = 3.618 * EX_EVI_S2 - 0.118` (exact affine transform -> `r = 1.0`).
     - `precip_minus_et0_*d == -et0_minus_precip_*d` (`32_` / `50_` manifest includes inverse twins or overlapping `3d/7d/14d/30d` aggregates!).
     - Rolling `3d`, `7d`, `14d`, `30d` VPD & ET0 blocks have high VIF; replace overlapping raw totals with **orthogonal incremental blocks** (`0–3d`, `4–7d`, `8–14d`, `15–30d`) + condition indices!
2. **Hierarchical Modality Ablation Ladder:**
   Evaluate marginal delta (`ΔRMSE`, `ΔPR-AUC`, `ΔMacro-F1`) step-by-step across forward-year folds:
   - `M0`: Village Weather + Climatology (`ERA5-Land` + `CHIRPS v3`) [Regional Floor]
   - `M1`: `M0` + Static Soil & Terrain (`SoilGrids/soildb 30m` + `GLO30`)
   - `M2`: `M1` + Standard S2 `VNIR` (`NDVI/EVI/MSAVI2`)
   - `M3`: `M2` + **S2 Red-Edge (`IRECI/S2REP`) + SWIR (`NDMI/OPTRAM/PSRI`)**
   - `M4`: `M3` + **Orbit-Consistent Linear S1 SAR (`sigma0_VV/VH, RVI4S1, CR`)**
   - `M5`: `M4` + **Thermal (`Landsat/ECOSTRESS` `CWSI_causal` + `TVDI`)**
   - `M6`: `M5` + **Proposed Custom Indices (`STSRPI`, `MRBT-WSI`, `CSA-ISI`)**
3. **Grouped Feature Attribution (Conditional Permutation & TreeSHAP):**
   Because collinear features split Gini/SHAP credit evenly, compute **grouped permutation importance** and **clustered SHAP sums** (grouping e.g. `Optical_Water`, `Optical_RE`, `SAR_Structure`, `Thermal_Stress`, `Weather_Short`, `Phenology_Stage`) inside every outer CV fold and report stability across folds (`importance_std`, sign consistency).
4. **Probability Calibration & Refusal Logic:**
   - Apply out-of-fold Isotonic or Platt scaling to binary stress/irrigation probabilities and split conformal prediction intervals (`90% coverage`) for continuous depletion/moisture.
   - **Abstain / Low-Confidence Rule:** Whenever optical+thermal age $> 30\text{ d}$ and `valid_pixel_fraction < 0.25`, output `confidence_tier = "LOW_CLOUD_FALLBACK"` rather than pretending plot-level precision.

---

## 6. Critical Missing Field Ground Truth Required Before Production Advisory

To move from Tier 2 proxy modeling to Tier 3 scientific defensibility and publishable custom indices, **five field datasets must be collected across a stratified subset of ~20–30 representative KIAAR plots** (spanning Bisnal, Kesarkoppa, and Nagaral; tiny `<0.25 ha` vs large `>1.0 ha`; plant vs ratoon; different irrigation methods):

| # | Required Ground-Truth Dataset | Exact Variables & Protocol | Target Minimum Collection Cadence | Validates What |
| :--- | :--- | :--- | :--- | :--- |
| **GT-1** | **Crop Calendar, Variety & Ratoon Register** | Exact planting date / ratoon cut-back date, cane variety (`Co 86032`, etc.), planting geometry/row spacing, harvest start/end dates | Once per plot-cycle (retrospective farm register + live updates) | `05b` onset detection accuracy, plant-vs-ratoon GDD targets, `STSRPI` |
| **GT-2** | **Field-Observed Growth Stage & Canopy Surveys** | Visually verified stage (`Germination`, `Tillering`, `Grand Growth`, `Maturity`), stalk height/count, SPAD/chlorophyll meter, LAI-2200/ceprometer checks, lodging/pest notes | Biweekly across 15–20 sentinel plots during full cycle | `STSRPI`, `IRECI/S2REP`, Boegh `LAI` recalibration for sugarcane |
| **GT-3** | **Real Irrigation & Management Logs** | Exact irrigation event date, method (drip / furrow / flood), pump hours × discharge (`L/hr`) -> mm depth, fertilizer/trash-mulch dates | Every irrigation event (farmer log / SmartCane app / flowmeter) | Breaks circular dependency on `03d_` auto-resets; validates `CSA-ISI` trigger timing & `Dr` closure |
| **GT-4** | **In-Situ Soil Hydraulic Lab + Root-Zone Moisture Probes** | Multi-depth soil moisture sensors (`15, 30, 60, 90 cm` TDR/capacitance) at 8–12 sentinel plots + lab texture/OC/EC & pressure-plate `FC (33 kPa)` / `WP (1500 kPa)` (building on pending SHC/mentor soil samples) | Hourly/daily continuous sensor logger + 1× lab characterization per soil unit | Direct validation of `MRBT-WSI`, `OPTRAM`, `S1 VV/CR`, SoilGrids calibration, and real root-zone water depletion |
| **GT-5** | **Physiological Stress & Final Harvest Outcomes** | Midday/pre-dawn Leaf Water Potential ($\Psi_{\text{leaf}}$) / porometer conductance during dry-down campaigns + final plot cane tonnage (`t/ha`) and mill **Brix / Pol / CCS %** | Targeted dry-down campaigns (4–6 dates/season) + harvest ticket per plot | Validates thermal `CWSI` / `MRBT-WSI`, ripening withhold rule (`M_ripen`), and sucrose/water productivity (`kg CCS / m³`) |
