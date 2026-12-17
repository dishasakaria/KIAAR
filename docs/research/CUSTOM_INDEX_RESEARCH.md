# Custom Agricultural Research Indices for Sugarcane Growth Stage Monitoring & Precision Irrigation

**Purpose:** Focused literature synthesis and formal mathematical design of **three original research indices** tailored to smallholder sugarcane cultivation across KIAAR (Bisnal, Kesarkoppa, Nagaral; ~0.088–1.95 ha plots in semi-arid northern Karnataka Vertisols).  
**Status of All Formulations Below:** **`[PROPOSED-RESEARCH]`** — Nothing in this document claims prior novelty without verification against existing published metrics, and nothing here may be deployed as an operational advisory until validated against independent field ground truth.

---

## 1. Focused Literature Review & Established Baseline Boundaries

### 1.1 Existing Knowledge & Known Bottlenecks in Sugarcane Remote Sensing
1. **Canopy Saturation & Monsoon Blindness in Sugarcane Phenology:**  
   Sugarcane transitions over a 10–14 month plant/ratoon cycle through Germination/Emergence (0–35 days), Tillering/Formative phase (35–100 days), Grand Growth stem elongation (100–270 days), and Maturity/Ripening (270–360+ days). Standard broadband vegetation indices (**NDVI**, **EVI**) saturate asymptotically once Leaf Area Index (`LAI`) exceeds 3–4 during dense canopy closure (`>50%` of the high-demand Grand Growth window). Narrow red-edge indices (**NDRE**, Gitelson's **CI\_rededge**, Frampton's **IRECI**, **S2REP**) retain monotonic linearity at high chlorophyll density, yet all optical sensors suffer 60–90% missingness during the Indian southwest monsoon (June–September), precisely overlapping peak elongation for many Adsali/Suru/Pre-seasonal cohorts. Meanwhile, C-band Sentinel-1 **VV/VH** backscatter and **CR (`VH/VV`)** / **RVI4S1** penetrate clouds continuously, with **VH** tracking stalk volumetric biomass accumulation and **VV** capturing shallow wetting events, though fixed **C-band SAR** still saturates at extreme biomass (`>80–100 t/ha`) where future **L-band NISAR** excels. Finally, relying on static calendar days after planting (e.g., [`07_growth_stage_model.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/07_growth_stage_model.py)) fails across hot/cool years and ignores ratoon regrowth vigor vs plant crops; Thermal-time (**GDD**) anchors physiology robustly when properly bounded.
2. **Mixed-Pixel & Temporal Bottlenecks in Thermal & Optical Canopy Water Stress:**  
   Idso's empirical **Crop Water Stress Index (`CWSI`)** physically relates `(Tc - Ta)` to atmospheric Vapor Pressure Deficit (`VPD`). However, on KIAAR plots averaging `0.3–0.6 ha` (min `0.088 ha`), Landsat 8/9 `ST_B10` has a **native 100 m pixel footprint (`1.0 ha`)** merely resampled to 30 m. Under partial cover (`Germination`, early `Tillering`, sparse stressed cane), hot dry Vertisol soil background inflates apparent `LST` and produces false high-stress `CWSI` spikes; simultaneously, cloud cover and 8–16 day revisit limit clear Landsat observations to ~4.1 per plot per year in the existing `2,294`-row KIAAR table. Published multi-source metrics attempt partial remedies: **TVDI / mTVDI** parameterize LST–VI triangular/trapezoidal dry/wet edges over scene ensembles; **OPTRAM** replaces thermal `LST` with 20 m SWIR shortwave transformed reflectance (`STR`) to map root-zone/topsoil moisture continuously every 5 days; **NVSWI** normalizes `NDVI/LST`; and **IDSI** (`VCI + TCI + SMI`) averages normalized anomalies. Yet none dynamically downweight thermal mixed-pixel soil artifacts as a causal function of 10 m canopy fraction (`f_vc`) while preserving strictly causal, quality-gated modality fusion across optical water absorption (**NDMI/OPTRAM**), thermal overheating (**CWSI/TVDI**), and orbit-consistent **Sentinel-1 SAR** drydown residuals under explicit atmospheric **VPD** coupling.
3. **Stage-Blind Irrigation Stress & The Sugarcane Ripening Paradox:**  
   Standard water-balance stress metrics (`depletion_mm / RAW`) treat irrigation need uniformly throughout the crop cycle (e.g., static `MAD = 0.60` in [`03d_water_balance.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/03d_water_balance.py), constant `Kc = 1.1` in `Smart-Cane-Backend-`'s `feat_irrigation_demand_index`, and stage-unweighted target depletion in `35_`–`55_`). Agronomically, sugarcane exhibits sharp **stage-asymmetric water sensitivity**: under **FAO-33/FAO-66**, water deficits during Tillering (`Ky ~ 0.75–1.0`) and Grand Growth (`Ky ~ 1.2–1.5`) cause severe irreversible stalk-length and tonnage losses, whereas during **Maturity / Ripening (`>270 d` / declining growth rate)** controlled soil dry-down (`p_allowable` increasing to `0.70–0.80`, mild stress) halts vegetative growth and induces **sucrose accumulation (higher Brix/CCS)**. Applying irrigation identically at Maturity reduces sugar recovery and wastes water.

---

## 2. Literature Comparison & Novelty Guardrail

Before claiming any originality, the table below checks existing published or project-internal frameworks against our proposed indices:

| Proposed Index | Nearest Published / Project Precedents | Exact Limitation Addressed Beyond Precedents |
| :--- | :--- | :--- |
| **`STSRPI`** *(Area A)* | **NDRE** / **IRECI** / **S2REP** (optical RE), **RVI4S1** / **DpRVI** (SAR), **NDVI×GDD** crop curves, **ESTARFM** gap-fill | Does NOT hallucinate cloudy optical reflectance via synthetic fusion or blind interpolation; combines **10 m early soil-adjusted greenness (`MSAVI2`) + 20 m non-saturating RE (`IRECI`/`NDRE`) + all-weather descending C-band `RVI4S1`** via explicit quality-weighted modality gating paired with **causal thermal-time velocity (`d/dGDD`)** to discriminate Germination, Tillering, Grand Growth, and Ripening onset. |
| **`MRBT-WSI`** *(Area B)* | **Idso CWSI**, **OPTRAM**, **TVDI/mTVDI**, **IDSI**, KIAAR `10_`/`12_` heuristics (`VCI+TCI+CWSI+SMCI`) | Drops ad-hoc NDVI mixing (VCI reflects slow biomass, not acute stomatal water deficit!) and non-causal plot lifetime scaling; introduces **fractional-cover deconvolved thermal weighting (`alpha_th(f_vc)`)** + **20 m SWIR `OPTRAM`/`NDMI` leaf water** + **descending-SAR causal dielectric residual** + **explicit time-decay & pixel-fraction quality weights** + **VPD demand interaction**. |
| **`CSA-ISI`** *(Area C)* | FAO-56 `Dr/TAW`, FAO-33 `Ky`, `Smart-Cane-Backend-` `IDI`, `VSWI`/`TSI` | Dynamically couples **stage-varying allowable depletion `p(stage)`**, **root-depth expansion `Zr(stage)`**, and **FAO-33 stage yield sensitivity `Ky(stage)`** with **observed remote-sensing canopy stress (`MRBT-WSI`)** AND a **ripening sucrose dry-down suppressor (`M_ripening`)** detected jointly from thermal-time age and senescence pigments (**PSRI**). |

---

## 3. Proposed Research Index A — Sugarcane Thermal-Structural Red-Edge Phenology Index (`STSRPI`)

### 3.1 Scientific Hypothesis
Fusing non-saturating **Sentinel-2 Red-Edge chlorophyll density (`IRECI` / `NDRE`)** with **soil-adjusted emergence greenness (`MSAVI2`)** and **cloud-penetrating Sentinel-1 linear polarization structure (`RVI4S1` / `CR = VH/VV`)**, weighted inversely by observation staleness and pixel contamination and conditioned on causal Growing Degree Days (`GDD`), yields a continuous, saturation-resistant sugarcane vigor and phenological trajectory capable of cleanly separating Tillering, Grand Growth, and Maturity even across heavy monsoon clouds and small plots.

### 3.2 Why Existing Indices Are Insufficient
- `NDVI` plateaus during late Tillering / Grand Growth (`NDVI ~ 0.72–0.85`), compressing stem-elongation differentiation (`100–270 days`).
- Existing KIAAR `05b` uses single-band 10 m weekly `NDVI` alone, failing under June–September monsoon gaps or misinterpreting mid-season drought dips as harvest resets.
- `11_` / `17_` Boegh `LAI = 3.618*EVI - 0.118` uses temperate wheat/barley coefficients and suffers 100% cloud blackout when Sentinel-2 is overcast.
- Unstratified SAR `dB` averages in `02d_` introduce log-bias and mix backscatter geometry with wet-soil spikes.

### 3.3 Proposed Mathematical Formulation
All temporal percentiles/min-max normalizations $\mathcal{N}_{\text{causal}}(\cdot)$ are computed strictly using causal past plot/cohort statistics ($t' < t$).

1. **Multi-band Optical Canopy Index ($P_{\text{opt},t}$):**
   Let $f_{vc,t} = \operatorname{clip}\left(\frac{\text{NDVI}_t - 0.12}{0.75 - 0.12}, 0, 1\right)^2$ be fractional canopy cover. Blend 10 m soil-adjusted emergence vigor with 20 m non-saturating Red-Edge chlorophyll density:
   $$P_{\text{opt},t} = \left(1 - f_{vc,t}\right)\,\mathcal{N}_{\text{causal}}(\text{MSAVI2}_t) + f_{vc,t}\,\mathcal{N}_{\text{causal}}(\text{IRECI}_t)$$
   *(Guard: if plot interior valid 20 m pixel count $< 4$ on `<0.18 ha` plots, substitute 10 m $\text{CI}_{\text{green}} = B_8/B_3 - 1$ for $\text{IRECI}$ to avoid border contamination, flagging `band_tier="10m_fallback"`.)*

2. **All-Weather SAR Structural Vegetation Index ($P_{\text{sar},t}$):**
   Compute linear backscatter power $\sigma^0 = 10^{\text{dB}/10}$ per descending relative orbit before polygon aggregation:
   $$\text{RVI4S1}_t = \frac{4\,\sigma^0_{\text{VH},t}}{\sigma^0_{\text{VV},t} + \sigma^0_{\text{VH},t}}, \qquad P_{\text{sar},t} = \mathcal{N}_{\text{causal, orbit}}(\text{RVI4S1}_t) \in [0, 1]$$

3. **Quality-Gated Modality Fusion ($V_{\text{fused},t}$):**
   Using exponential age decay $\lambda_{\text{opt}} = \ln(2)/14\,\text{d}^{-1}$ and $\lambda_{\text{sar}} = \ln(2)/12\,\text{d}^{-1}$ with valid polygon fraction $\nu_t \in [0,1]$:
   $$w_{\text{opt},t} = \nu_{\text{opt},t} \exp(-\lambda_{\text{opt}}\,\Delta d_{\text{opt}}), \qquad w_{\text{sar},t} = \nu_{\text{sar},t} \exp(-\lambda_{\text{sar}}\,\Delta d_{\text{sar}}) \cdot 0.85$$
   $$V_{\text{fused},t} = \frac{w_{\text{opt},t}\,P_{\text{opt},t} + w_{\text{sar},t}\,P_{\text{sar},t}}{w_{\text{opt},t} + w_{\text{sar},t} + \epsilon}$$

4. **Phenological Progression Index ($\text{STSRPI}_t$) & Phase State Vector:**
   Define causal thermal-time normalization $g_t = \operatorname{clip}(\text{GDD}_t / \text{GDD}_{\text{mat}}, 0, 1.3)$ (reference sugarcane thermal maturation span $\approx 3,800\text{–}4,200\;^\circ\text{C}\cdot\text{d}$ at $T_{\text{base}}=10^\circ\text{C}$, localized by plant vs ratoon) and finite-difference canopy thermal velocity $r_t = \Delta V_{\text{fused}} / \max(\Delta \text{GDD}, 25)$ over 14–30 day lookbacks:
   $$\text{STSRPI}_t = V_{\text{fused},t} \cdot \left(1 + \eta\,\tanh(\kappa\,r_t)\right) \cdot \operatorname{clip}(g_t / 0.15, 0.25, 1.0)$$
   With accompanying explicit stage-separation axes $(g_t,\; V_{\text{fused},t},\; r_t,\; \text{PSRI}_t)$ replacing fixed day thresholds `<36, <101, <271`.

### 3.4 Required Input Variables
- **From proposed S2 extraction:** `B3`, `B4`, `B5`, `B6`, `B7`, `B8`, `B2` (PSRI), valid pixel count, plot polygon fraction (`>=0.20`).
- **From improved S1 extraction:** Linear-power `sigma0_VV`, `sigma0_VH` (orbit-separated DESCENDING), `valid_pixel_count`.
- **From meteorological forcing:** Daily `Tmax`, `Tmin` (`ERA5-Land` / on-site `WeatherStation`) -> causal cycle `GDD_t`.

### 3.5 Expected Physical & Agronomic Interpretation
- **Germination (`V_fused < 0.25, r_t >= 0, g_t < 0.15`):** Dominated by soil-corrected `MSAVI2` suppressing Vertisol soil-moisture darkness; avoids false greenness spikes from bare wet soil.
- **Tillering (`0.25 <= V_fused < 0.65, r_t > 0, 0.15 <= g_t < 0.35`):** Rising structural cross-pol volume (`RVI4S1`) + accelerating `MSAVI2/IRECI` slope track shoot emergence and canopy closure.
- **Grand Growth (`V_fused >= 0.65, r_t ≈ +0.05..0.25, 0.35 <= g_t < 0.78`):** `IRECI` and `RVI4S1` track continued stem biomass & chlorophyll density well after `NDVI` saturates.
- **Maturity / Ripening (`g_t >= 0.78, r_t <= 0, rising PSRI_t`):** Negative canopy vigor rate combined with elevated thermal accumulation and carotenoid-to-chlorophyll senescence (`PSRI`) signals sucrose partitioning & harvest readiness.

### 3.6 Sensitivity Across Growth Stages
High across **all four stages** specifically because component weights transition seamlessly (`MSAVI2` -> `IRECI` -> `RVI4S1` -> `PSRI`), avoiding both sparse-soil artifacts in Germination and red-band saturation in Grand Growth.

### 3.7 Potential Limitations & Confounding Factors
1. Without ground planting/ratoon onset dates, initial $\text{GDD}_t = 0$ still depends on remote-sensing cycle-break detection (`05b`-style breakpoint upgraded with `MSAVI2`/`BSI`/`CR`), introducing $\pm 7\text{–}14$ d onset uncertainty.
2. Small plots (`<0.18 ha`, e.g., `BE8` `0.088 ha`) contain too few 20 m pixels, forcing 10 m fallback (`CI_green` + `MSAVI2` + `S1`), slightly lowering Grand Growth chlorophyll linearity.
3. Heavy lodging due to monsoon winds elevates surface scattering (`VV`) and drops `VH/VV` temporarily, potentially mimicking partial senescence unless flagged by GLCM texture / wind speed.

### 3.8 Related Published Research
Builds physically upon Huete/Qi `MSAVI2` (1994), Frampton `IRECI` (2013), Charbonneau/Nasirzadehdizaji `RVI4S1`, and Merzlyak `PSRI` (1999), and adapts thermal-time phenology coupling principles studied in sugarcane SAR-optical fusion literature — without mimicking simple gap-filled `NDVI` composites.

### 3.9 Validation Protocol & Baseline Comparison
- **Primary ground truth needed:** Multi-year KIAAR field logs of true planting/ratoon dates, variety (`Co 86032` vs others), weekly/biweekly field BBCH/phenological stage labels, and harvest dates/tonnage across plots.
- **Quantitative tests:** Nested plot-grouped + forward-year multi-class F1, Cohen's kappa, and onset RMSE (days) comparing `(a)` existing [`07_growth_stage_model.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/07_growth_stage_model.py) day cutoffs, `(b)` `NDVI`+`GDD` only, `(c)` `S1` only, and `(d)` full `STSRPI` + $(g_t, V_{\text{fused},t}, r_t, \text{PSRI}_t)$.

---

## 4. Proposed Research Index B — Multi-Sensor Radiometric-Backscatter-Thermal Water Stress Index (`MRBT-WSI`)

### 4.1 Scientific Hypothesis
Water stress manifests asynchronously across plant-atmosphere interfaces—first as rising canopy temperature from stomatal closure (`TIR`), followed by declining leaf liquid water thickness (`SWIR`), reduced shallow soil-canopy dielectric constant (`SAR`), and finally chlorophyll/vigor degradation (`RE/VNIR`). Conditioning a quality-weighted consensus of **cover-deconvolved causal thermal stress (`CWSI`/`TVDI`)**, **20 m SWIR canopy moisture deficit (`1 - OPTRAM` / `1 - NDMI`)**, and **causal descending C-band dielectric drydown residuals (`VV/CR`)** on current canopy fraction ($f_{vc}$) and atmospheric evaporative demand (`VPD`) will outperform any single-sensor stress indicator across both cloudy monsoon transitions and fragmented smallholder plots.

### 4.2 Why Existing Indices Are Insufficient
- **Landsat `CWSI` (`08_`/`44_`):** Unusable during cloud cover (~15–20 obs/plot over 7 yrs!), mixes bare hot soil into 100 m (`1.0 ha`) TIR pixels on partial canopies (`NDVI < 0.55`), and captures only morning ~10:30 AM IST conditions before afternoon peak VPD stress.
- **Sentinel-2 `NDWI` in baseline (`02b_`/`28_`):** Computes McFeeters Green-NIR `(B3-B8)/(B3+B8)` — NOT SWIR liquid-water absorption — omitting direct canopy water thickness (`NDMI`/`GVMI`/`OPTRAM`).
- **Project `10_`/`12_` Health Scores:** Unvalidated, non-causal min-max sums placing 25–35% weight on historical NDVI (`VCI`) — conflating thin/young stands with acutely thirsty cane — and defaulting missing SAR/LAI terms silently to `50`.

### 4.3 Proposed Mathematical Formulation
Construct three normalized stress channels $S_{\text{th},t},\; S_{\text{opt},t},\; S_{\text{sar},t} \in [0, 1]$ ($0=$ unstressed/wet, $1=$ severe water stress), each strictly causal ($t' < t$):

1. **Cover-Deconvolved Thermal Stress Channel ($S_{\text{th},t}$):**
   $$S_{\text{th},t} = \operatorname{clip}\left(0.5\,\text{CWSI}_{\text{causal},t} + 0.5\,\text{TVDI}_{\text{same-scene},t},\; 0,\; 1\right)$$
   *(If same-scene Landsat optical NDVI/MSAVI2 from `02e_` or ECOSTRESS ESI is available, $\text{TVDI}$ removes dry/wet soil endmember shifts; otherwise use causal `CWSI_rel`.)*  
   Thermal reliability weight explicitly suppresses bare-soil thermal contamination under sparse canopy:
   $$\alpha_{\text{th},t} = w_{\text{th},0} \cdot \operatorname{clip}\left(\frac{f_{vc,t} - 0.15}{0.65 - 0.15}, 0.10, 1.0\right) \cdot \nu_{\text{tir},t} \cdot \exp(-\lambda_{\text{th}}\,\Delta d_{\text{th}})$$
   with $\lambda_{\text{th}} = \ln(2)/5\,\text{d}^{-1}$ (fast thermal memory decay).

2. **20 m SWIR Canopy & Soil Moisture Deficit Channel ($S_{\text{opt},t}$):**
   Using 20 m Sentinel-2 (or 30 m Landsat same-scene):
   $$S_{\text{opt},t} = 1 - \operatorname{clip}\left(0.6\,\text{OPTRAM}_{W,\text{causal},t} + 0.4\,\mathcal{N}_{\text{causal}}(\text{NDMI}_t),\; 0,\; 1\right)$$
   Reliability weight peaks across both bare soil (where OPTRAM works) and closed canopy:
   $$\alpha_{\text{opt},t} = w_{\text{opt},0} \cdot \nu_{\text{swir},t} \cdot \exp(-\lambda_{\text{opt}}\,\Delta d_{\text{opt}}), \qquad \lambda_{\text{opt}} = \ln(2)/10\,\text{d}^{-1}$$

3. **Causal Orbit-Consistent SAR Dielectric Drydown Channel ($S_{\text{sar},t}$):**
   Using strictly descending-orbit causal robust Z-scores ($t' < t$ within matching phenological window $\pm 30\,\text{d}$ DOY seasonality to isolate drying deviations from slow biomass growth):
   $$z_{\text{dry},t} = -0.65\,z_{\text{causal, seasonal}}(\sigma^0_{\text{VV,desc},t}) - 0.35\,z_{\text{causal, seasonal}}(\text{CR}_{\text{desc},t})$$
   $$S_{\text{sar},t} = \Phi_{\text{logistic}}\left(z_{\text{dry},t}\right) = \frac{1}{1 + \exp(-z_{\text{dry},t})}$$
   Weight decreases slightly at very high LAI ($f_{vc} > 0.85$) where C-band signal attenuates soil visibility:
   $$\alpha_{\text{sar},t} = w_{\text{sar},0} \cdot (1 - 0.35\,f_{vc,t}) \cdot \nu_{\text{sar},t} \cdot \exp(-\lambda_{\text{sar}}\,\Delta d_{\text{sar}}), \qquad \lambda_{\text{sar}} = \ln(2)/12\,\text{d}^{-1}$$

4. **Demand-Coupled Consensus Index ($\text{MRBT-WSI}_t$):**
   $$S_{\text{consensus},t} = \frac{\alpha_{\text{th},t}\,S_{\text{th},t} + \alpha_{\text{opt},t}\,S_{\text{opt},t} + \alpha_{\text{sar},t}\,S_{\text{sar},t}}{\alpha_{\text{th},t} + \alpha_{\text{opt},t} + \alpha_{\text{sar},t} + \epsilon}$$
   Modulate stress by multi-day atmospheric evaporative demand (`VPD_7d` vs seasonal normal):
   $$\text{MRBT-WSI}_t = \operatorname{clip}\left(S_{\text{consensus},t} \cdot \left[1 + \beta_{\text{vpd}}\,\left(\mathcal{N}_{\text{causal}}(\text{VPD}_{7\text{d},t}) - 0.5\right)\right],\; 0,\; 1\right)$$
   accompanied unconditionally by **`confidence_score_t = min(1, alpha_total / alpha_nominal)`** and **`dominant_modality_t`** so downstream irrigation advisories never mistake a low-confidence SAR-only extrapolation for direct thermal measurement.

### 4.4 Required Input Variables
- S2 `B4`, `B8`, `B11`, `B12` (`f_vc`, `NDMI`, `OPTRAM_W`), valid fraction & acquisition age;
- Landsat `C2 L2SP` + `02e_` optical (`LST_c`, `CWSI`, `TVDI`) and/or `ECOSTRESS` `LST`/`ESI`;
- S1 `DESCENDING` linear `VV`, `VH`, seasonal causal Z-scores;
- `ERA5-Land` / Open-Meteo `IFS` `VPD_7d` (or on-site WeatherStation `VPD`).

### 4.5 Expected Physical & Agronomic Interpretation
- Values near `0.0–0.25`: cool transpiring canopy, hydrated leaves (high SWIR water), wet topsoil dielectric response -> minimal stomatal resistance.
- Values `0.35–0.65`: mild-to-moderate demand imbalance during dry-down cycles.
- Values `>0.65` with high `confidence_score_t`: concordant thermal overheating + SWIR water drop + dry SAR residual -> active physiological water stress.

### 4.6 Sensitivity Across Growth Stages
- **Germination / Early Tillering:** Thermal weight `alpha_th` automatically downweights noisy 100 m bare soil pixels while **SAR `VV`** + **SWIR `OPTRAM`** accurately track surface soil drying at 10–20 m!
- **Grand Growth (`f_vc > 0.7`):** Thermal `CWSI/TVDI` + canopy `NDMI/GVMI` dominate (`alpha_th` + `alpha_opt` high) while C-band SAR weight softly attenuates as stalk height shields the ground.

### 4.7 Potential Limitations & Confounding Factors
1. Without calibrated in-situ sensors, baseline prior weights $(w_{\text{th},0}, w_{\text{opt},0}, w_{\text{sar},0}, \beta_{\text{vpd}})$ must begin as constrained Bayesian priors (`e.g. 0.45, 0.35, 0.20, 0.25`) and be empirically learned/ablated once field moisture/leaf water potential measurements arrive.
2. Recent rainfall or overhead irrigation temporarily wets leaf surfaces and topsoil, increasing `S1 VV` and SWIR absorption rapidly even when deeper root-zone depletion persists unless combined with Stage-Aware Water Balance (`CSA-ISI`).
3. Seasonal causal DOY window (`+/-30d`) requires $\ge 2$ historical years per plot before reaching full stability (`2019–2020` cold-start burn-in must be flagged low confidence).

### 4.8 Related Published Research
Extends Sadeghi et al. (2017) `OPTRAM`, Sandholt et al. (2002) `TVDI`, Idso (1982) `CWSI`, and multi-sensor `IDSI` concepts, explicitly solving small-plot 100 m TIR contamination (`alpha_th(f_vc)`) and cloud-driven missingness decay (`alpha_k`) ignored by uniform linear indices (`10_`, `12_`).

### 4.9 Validation Protocol & Baseline Comparison
- **Primary ground truth needed:** Point TDR/capacitance soil moisture profiles (`15, 30, 60, 90 cm`), pre-dawn/midday leaf water potential ($\Psi_{\text{leaf}}$) or stomatal conductance ($g_s$), and plot-level rainfall/irrigation records.
- **Evaluation:** Rank correlation (Spearman) and partial $R^2$ against measured soil moisture deficit & stomatal stress under cloudy vs clear conditions, and forward-year ROC-AUC / PR-AUC vs single sensors (`CWSI` alone, `NDMI` alone, `OPTRAM` alone, `S1 VV` alone, and `10_`/`12_` composites).

---

## 5. Proposed Research Index C — Crop-Stage-Aware Root-Zone Irrigation Stress Index (`CSA-ISI`)

### 5.1 Scientific Hypothesis
Expressing daily water deficit relative to **growth-stage-varying allowable depletion thresholds ($p(\text{stage}_t)$)** and **stage-specific yield sensitivity factors ($K_y(\text{stage}_t)$)**, fused dynamically with multi-sensor remote sensing stress (`MRBT-WSI_t`) and filtered by a physiological **ripening-suppression term**, identifies actionable irrigation triggers far more accurately than stage-blind root-zone depletion thresholds and prevents yield/sucrose losses from either under-irrigation in Grand Growth or detrimental over-irrigation during Maturity.

### 5.2 Why Existing Indices Are Insufficient
- [`03d_water_balance.py`](file:///c:/Users/My%20Document/OneDrive/Desktop/KIAAR/03d_water_balance.py) fixes `MAD = 0.60` uniformly across Germination, Grand Growth, and Ripening, and auto-resets water balance without recorded farm irrigation.
- Benchmark `35_`–`55_` predicts `depletion_mm` unconditionally — an identical `28 mm` deficit triggers the same urgency alert in delicate shallow-rooted `Germination` (`RAW ≈ 18 mm`), dense high-ET `Grand Growth` (`RAW ≈ 75 mm`), and harvest-drying `Maturity` (`p_allowable ≈ 0.75`).
- `Smart-Cane-Backend-`'s `feat_irrigation_demand_index` assumes fixed `Kc = 1.1` and fixed soil `FC = 60% / PWP = 20%`.

### 5.3 Proposed Mathematical Formulation
1. **Stage-Adaptive Root-Zone Parameters:**
   From [`STSRPI`](#3-proposed-research-index-a--sugarcane-thermal-structural-red-edge-phenology-index-stsrpi) stage classification $s_t \in \{\text{Germination}, \text{Tillering}, \text{Grand Growth}, \text{Maturity}\}$ (with probabilistic stage memberships $\pi_{s,t}$ summing to 1):
   - Effective rooting depth $Z_r(s_t)$: smooth ramp from $0.30\,\text{m}$ (Germination) $\rightarrow 0.90\,\text{m}$ (Tillering) $\rightarrow 1.50\,\text{m}$ (Grand Growth / Maturity), calibrated per local Vertisol profile depth.
   - Total Available Water: $\text{TAW}_t = (\theta_{\text{FC}} - \theta_{\text{WP}})\cdot 1000 \cdot Z_r(s_t)\;[\text{mm}]$.
   - Stage-adaptive Management Allowed Depletion ($p(s_t)$, adapted from FAO-56 Table 22 & sugarcane agronomy):
     - Germination: $p = 0.45$ (sensitive shallow shoots/crusting)
     - Tillering: $p = 0.55$
     - Grand Growth: $p = 0.50\text{–}0.55$ (peak turgor needed for internode elongation)
     - Maturity / Ripening: $p = 0.75$ (deliberate moderate stress for sucrose storage; trigger only beyond wilting-risk threshold)
   - Critical & Trigger Water Depths: $\text{RAW}_t = p(s_t)\,\text{TAW}_t$.

2. **Hydraulic Stress Ratio ($H_t$) & Atmospheric Demand Balance ($B_t$):**
   *(Requires real recorded irrigation $I_t$ for closure; while $I_t$ is unavailable, track water-balance residual and denote explicitly `simulation_proxy`)*:
   $$H_t = \operatorname{clip}\left(\frac{D_{r,t} - 0.5\,\text{RAW}_t}{\text{RAW}_t - 0.5\,\text{RAW}_t},\; 0,\; 1.5\right)$$
   $$B_t = \operatorname{clip}\left(\frac{\sum_{j=0}^{2} ET_{c,t+j}(s_t) - \sum_{j=0}^{2} P_{\text{eff},t-j}}{\max(\text{RAW}_t - D_{r,t}, 5)},\; 0,\; 1.0\right)$$
   using dynamic $K_c(t) = K_{c,\min} + (K_{c,\max} - K_{c,\min})\cdot f_{vc,t}^{0.75}$ informed by `STSRPI` rather than step-constant monthly NDVI bins.

3. **Agronomic Sensitivity Weighting & Ripening Guard ($\text{CSA-ISI}_t$):**
   Apply FAO-33/FAO-66 sugarcane yield-response sensitivity ($K_y(\text{Germ}) = 0.75,\; K_y(\text{Till}) = 0.90,\; K_y(\text{Grand}) = 1.25,\; K_y(\text{Mat}) = 0.15$) and forecast rain relief factor $\psi_{\text{rain},t} = \max(0, 1 - P_{\text{forecast,48h}} / \max(ET_{c,\text{48h}}, 2))$:
   $$\text{CSA-ISI}_t = \left[\gamma\,H_t + (1 - \gamma)\,\text{MRBT-WSI}_t + 0.25\,B_t\right] \cdot \frac{K_y(s_t)}{1.25} \cdot \psi_{\text{rain},t} \cdot \left(1 - M_{\text{ripen},t}\right)$$
   where the **Maturity Ripening Mask** is active only during late high-GDD ripening ($g_t \ge 0.80$ & senescence rising via `PSRI` while $D_{r,t} < 0.85\,\text{TAW}_t$):
   $$M_{\text{ripen},t} = 0.65 \cdot \mathbb{I}(s_t = \text{Maturity}) \cdot \operatorname{clip}\left(\mathcal{N}_{\text{causal}}(\text{PSRI}_t), 0, 1\right) \cdot \left(1 - \operatorname{clip}\left(\frac{D_{r,t} - 0.80\,\text{TAW}_t}{0.20\,\text{TAW}_t}, 0, 1\right)\right)$$
   Output range $\approx [0, 1.5]$ maps directly into advisory action tiers (`<0.35 Defer`, `0.35-0.65 Monitor/Pre-Schedule`, `0.65-1.0 Irrigate Soon`, `>1.0 Critical Priority`, or `Ripening Withhold Advisory`).

### 5.4 Required Input Variables
- Upstream indices: **`STSRPI`** stage & thermal age $g_t$, **`MRBT-WSI`** + confidence score;
- Hydraulic soil parameters: Lab-calibrated (SHC/SoilGrids/30 m OpenLandMap) $\theta_{\text{FC}}, \theta_{\text{WP}}$, effective Vertisol rooting depth $Z_r$;
- Meteorological forcing & forecast: Daily `ERA5-Land`/`WeatherStation` $ET_0$ + Open-Meteo 48–72 h forecast precipitation $P_{\text{forecast,48h}}$;
- **Critical management input:** Actual plot irrigation logs ($I_t$, date & mm depth/duration) and variety duration class (12-month Suru vs 14–18 month Adsali).

### 5.5 Expected Physical & Agronomic Interpretation
Transforms dimensionless EO dryness signals into **marginal agronomic utility per millimeter of irrigation**: flagging a plot in `Grand Growth` at `50%` depletion ahead of a `Maturity` plot at `68%` depletion, while preventing false emergency triggers just prior to verified 48 h monsoon showers or intentional pre-harvest dry-down.

### 5.6 Sensitivity Across Growth Stages
Explicitly stage-stratified by design via $Z_r(s_t)$, $p(s_t)$, $K_y(s_t)$, and $M_{\text{ripen},t}$ — resolving the central biological failure mode of uniform-threshold soil water balances.

### 5.7 Potential Limitations & Confounding Factors
1. **Strict Ground-Truth Dependency:** Current missingness of plot irrigation logs ($I_t$) prevents running an open-loop true root-zone balance $D_{r,t}$ without resetting artificially; until KIAAR farmers log irrigations (e.g., via `SmartCane` mobile app feedback), `CSA-ISI` should run **observation-anchored (`gamma -> 0.2` favoring `MRBT-WSI`)** rather than trusting unforced modeled $D_{r,t}$.
2. Sugarcane Vertisol cracking in Belagavi/Bagalkot bypasses topsoil wetting via preferential flow — lab pressure-plate hydraulic parameters and multi-depth soil moisture sensors (`15, 45, 75 cm`) are essential to calibrate $Z_r$ and $\text{TAW}$.
3. Inter-plot drainage/canal seepage (shallow water tables near Ghataprabha/Krishna command canals, checkable via `India-WRIS`/CGWB) can supply subsurface capillary upflow unmodeled by 1D bucket water balances.

### 5.8 Related Published Research
Integrates Allen et al. (1998) **FAO-56** dynamic $K_c$/$p$/$Z_r$, Doorenbos & Kassam (1979) **FAO-33** / Steduto et al. (2012) **FAO-66** yield-response factor $K_y$, and sugarcane controlled-deficit ripening physiology — going substantially beyond stage-constant `IDI` ratios (`Smart-Cane-Backend-`) or uncalibrated linear blends (`10_`/`12_`).

### 5.9 Validation Protocol & Baseline Comparison
- **Primary ground truth needed:** Plot irrigation dates/volumes, multi-depth soil moisture probes, harvest cane weight (`t/ha`), and **sucrose quality (`Brix / Pol / CCS %`)** to confirm ripening withholding preserves sugar without penalizing tonnage!
- **Baselines to beat:** Fixed `MAD=0.60` FAO-56 schedule (`03d_`), unconditional RF `depletion_mm` threshold (`39_`/`41_`), and stage-blind thermal `CWSI > 0.5` alerts — scored on **water-use efficiency (`kg sucrose / m³ water`), missed peak-demand stress days, and false ripening alerts**.
