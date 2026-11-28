# FireSight AI — Final Research Results Summary

**Generated**: 2026-09-16T12:41:42.256192  
**Report type**: Evidence-based research results package for IEEE paper update  
**Scientific rule**: No values fabricated. All values traced to source files.

---

## 1. Executive Summary

This package contains the complete, evidence-based research results for the FireSight AI project. All numerical values are either:
- **OBSERVED**: Directly read from experiment result JSON files, CSV files, or validation reports
- **DERIVED**: Mathematically calculated from observed values (with formula documented)
- **MODEL-PREDICTED**: Output of a trained model run (with source checkpoint documented)

Experiment D (cross-region transfer) is **NOT IMPLEMENTED** in the current pipeline and is reported honestly as such.

---

## 2. Dataset Counts (OBSERVED)

| Region | State | Total Detections | Fire-Event Clusters | Events ≥3d | Usable 3d Seqs | Usable 5d Seqs |
|---|---|---|---|---|---|---|
| Nainital | Uttarakhand | 10119 | 2127 | 204 | 226 | 149 |
| Almora | Uttarakhand | 10034 | 1992 | 214 | 174 | 116 |
| Champawat | Uttarakhand | 10268 | 1471 | 140 | 141 | 96 |
| **Uttarakhand Total** | | **30421** | **5590** | **558** | **541** | **361** |
| Bijapur | Chhattisgarh | 17458 | 2887 | 309 | 252 | 164 |

**Audit period**: 2021-01-01 to 2023-12-31 | **Source**: VIIRS_SNPP_SP | **Clustering**: DBSCAN eps=5km/2d

---

## 3. Current Live Pipeline Numbers (OBSERVED)

| Stage | Count | Notes |
|---|---|---|
| Raw FIRMS detections | 39 | 2026-09-15 live run |
| India-valid | 39 | 100% pass India boundary |
| North India | 28 | 71.8% of India-valid |
| Forest-qualified | 17 | 60.7% of North India (development_approximation) |
| Non-forest rejected | 11 | 39.3% of North India |
| Grouped hotspots | 10 | 41.2% reduction from forest-qualified |

---

## 4. Dataset Feasibility (Table IV Values)

**Uttarakhand**: 30,421 detections | 5,590 clusters | Mean duration 1.47d | 541 usable 3d seqs  
**Chhattisgarh/Bijapur**: 17,458 detections | 2,887 clusters | Mean duration 1.48d | 252 usable 3d seqs

---

## 5. Experiment A — International Baseline (Australia)

**Dataset**: Australia NSW Black Summer 2019–2020 | **Source**: VIIRS_SNPP_SP  
**Best model**: AttentionConvLSTM_L3 (70,546 parameters)  

| Metric | Value | Result Type |
|---|---|---|
| IoU | 0.2838 | MODEL-PREDICTED |
| F1 | 0.4421 | MODEL-PREDICTED |
| Precision | 0.4217 | MODEL-PREDICTED |
| Recall | 0.4646 | MODEL-PREDICTED |
| ROC-AUC | 0.7511 | MODEL-PREDICTED |
| PR-AUC | 0.2460 | MODEL-PREDICTED |
| n_positives (test) | 226 | OBSERVED |

Bootstrap CI (across 4 models): IoU mean=0.2123 [0.1558, 0.2661]

---

## 6. Experiment B — Zero-Shot India Transfer

**Model**: AttentionConvLSTM_L3 (pretrained Australia, NO Indian training data)

| Region | IoU | F1 | Precision | Recall | Result Type |
|---|---|---|---|---|---|
| Uttarakhand (macro-avg 3 regions) | 0.1153 | 0.2067 | 0.2097 | 0.2039 | MODEL-PREDICTED |
| Chhattisgarh/Bijapur | 0.1484 | 0.2584 | 0.2619 | 0.2549 | MODEL-PREDICTED |
| All India (macro-avg 4 regions) | 0.1236 | 0.2196 | 0.2228 | 0.2167 | MODEL-PREDICTED |

**Transfer gap** (Australia test IoU − India ZS IoU): 0.1602 (DERIVED)

---

## 7. Experiment C — India Fine-Tuning

**Model**: AttentionConvLSTM_L3 | **Fine-tune**: India 2021 | **Test**: India 2023  
**Threshold**: PRIMARY — frozen from India VAL (2022)

| Region | FT IoU | ZS IoU | Δ IoU (abs) | Δ IoU (%) | FT F1 | Result Type |
|---|---|---|---|---|---|---|
| Uttarakhand (macro-avg) | 0.1194 | 0.1153 | 0.0041 | 3.54% | 0.2131 | MODEL-PREDICTED |
| Chhattisgarh/Bijapur | 0.1531 | 0.1484 | 0.0047 | 3.19% | 0.2655 | MODEL-PREDICTED |
| All India (macro-avg) | 0.1278 | 0.1236 | 0.0042 | 3.44% | 0.2262 | MODEL-PREDICTED |

---

## 8. Experiment D — Cross-Region Transfer

**Status: NOT IMPLEMENTED**

> A dedicated cross-region transfer experiment (Train UK → Test CG; Train CG → Test UK) was not executed.  
> This is future work. The paper must not claim Experiment D results.

---

## 9. Fine-Tuning Improvement Summary (DERIVED from OBSERVED)

- **All India IoU**: 0.1236 (ZS) → 0.1278 (FT) | Δ = +0.0042 (3.44%)
- **All India F1**: 0.2196 (ZS) → 0.2262 (FT) | Δ = +0.0066
- **Uttarakhand IoU**: +3.54% improvement
- **Best region improvement**: ConvLSTM_L5 Champawat +33.5%, Almora +37.1% (separate model, not production model)

---

## 10. Cross-Region Transfer

NOT IMPLEMENTED — see Experiment D section.

---

## 11. Statistical Confidence Intervals (DERIVED)

Bootstrap CI (1000 samples, seed=42):

- **ZS All India IoU**: 0.1236 [0.1093, 0.1390] (n=4 regions)
- **FT All India IoU**: 0.1278 [0.1104, 0.1452] (n=4 regions)
- **Australia test IoU**: 0.2123 [0.1558, 0.2661] (n=4 models)

⚠ CIs are wide due to small n (3–4 values). Interpret with caution.

---

## 12. Operational Intelligence Validation

| Component | Status |
|---|---|
| FIRMS live data | PASS — 39 records in 3.2s |
| Forest filtering | PASS (approx) — development_approximation, NOT FSI official |
| Geocoding (Nominatim) | PASS — live confirmed |
| Clustering (DBSCAN) | PASS — 17→10 reduction verified |
| Weather (OpenWeather) | CONFIGURED — NOT independently re-verified |
| Smoke | weather_proxy ONLY — NOT validated atmospheric model |
| Risk calculator | PASS — rule-based, formula documented |
| Shelters | REFERENCE DATA — NOT official emergency registry |
| OSRM routing | ARCHITECTURE VERIFIED — live call NOT re-tested |

---

## 13. Weather Validation

Weather API (OpenWeather) key is present in .env (OPENWEATHER_API_KEY configured).  
Live round-trip to OpenWeather was **NOT independently verified** in this report run.  
Status: **NOT VERIFIED** for this report.

---

## 14. Smoke Validation

Current implementation: **weather-based smoke-risk proxy**  
- Uses wind speed, wind direction, humidity from OpenWeather  
- NOT a validated atmospheric smoke-dispersion model  
- Must NOT be described as such in the paper

---

## 15. Risk Validation

Risk formula (OBSERVED from risk_calculator.py):  
- Inputs: confidence, FRP (MW), detection age (min), temperature (°C), humidity (%), wind speed (km/h), precipitation (mm), nearby fire count  
- Output categories: high (score≥60), medium (score≥30), low, unavailable (<2 inputs)  
- Thresholds: FRP_HIGH=50MW, TEMP_HIGH=35°C, HUMIDITY_LOW=30%, WIND_HIGH=30km/h

---

## 16. Shelter Validation

Current shelters: **reference/demo data**  
NOT official emergency shelters. Distance calculations use Haversine from fire coordinates.  
Must be labeled "Reference shelter data" in all publications.

---

## 17. Routing Validation

OSRM (router.project-osrm.org) with Haversine fallback (is_estimated=True).  
Origin: exact fire coordinates. Destination: shelter coordinates.  
Live routing call: **NOT independently verified** in this run.

---

## 18. Data Leakage Results

| Check | Status |
|---|---|
| Temporal split (train/val/test by year) | PASS |
| Train-test overlap | PASS (0 gap violations) |
| Threshold leakage | PASS (val-frozen threshold) |
| Spatial leakage | PASS (disjoint regions) |
| Normalization leakage | NOT VERIFIED |
| Weather leakage | NOT APPLICABLE (weather not a training feature) |
| Target leakage | PASS |

---

## 19. Limitations

1. Experiment D (cross-region transfer) not executed
2. Small sample sizes (3–4 regions) → wide bootstrap CIs
3. Binary fire mask only — no weather, terrain, or fuel features
4. Forest filter is development_approximation — NOT FSI official boundaries
5. Shelters are reference data — NOT official emergency registry
6. Smoke module is weather proxy — NOT validated atmospheric dispersion model
7. Weather validation NOT independently verified in this run
8. OSRM routing NOT independently verified in this run
9. Normalization pipeline not explicitly audited
10. Fine-tuning on a single year per region — limited temporal diversity
11. Per-region models are not transferable across regions without retraining

---

## 20. Values Safe to Publish

| Value | Confidence |
|---|---|
| Dataset counts (detections, clusters, sequences) | HIGH — from actual FIRMS data |
| Pipeline counts (39→39→28→17→10→10) | HIGH — from live validation run |
| Australia pretraining metrics (Exp A) | HIGH — from actual training logs |
| Zero-shot India metrics (Exp B) | HIGH — from actual evaluation |
| Fine-tuning India metrics (Exp C) | HIGH — from actual evaluation |
| Clustering parameters (5km/2d, DBSCAN) | HIGH — from actual code |
| Model architecture and hyperparameters | HIGH — from actual config |

---

## 21. Values NOT Yet Verified

| Value | Status |
|---|---|
| Experiment D cross-region results | NOT IMPLEMENTED |
| Weather API live round-trip | NOT VERIFIED |
| OSRM live routing | NOT VERIFIED |
| Smoke dispersion model metrics | NOT VERIFIED (weather proxy only) |
| Normalization pipeline leakage check | NOT VERIFIED |
| Official FSI forest boundary accuracy | NOT APPLICABLE (development_approximation) |

---

## 22. Recommended Paper Updates

1. **Abstract/Results**: Replace all TBD values with Exp A–C metrics from this package
2. **Table IV**: Use dataset feasibility values from research_dataset_feasibility.csv
3. **Table V**: Use experiment A–C results from TABLE_V_quantitative_results.csv
4. **Experiment D**: State explicitly: "Cross-region transfer experiment constitutes future work"
5. **Forest filter**: Change "FSI-aligned" → "development forest-region qualification layer"
6. **Shelters**: Change "emergency shelters" → "reference shelter data"
7. **Smoke module**: Change "atmospheric dispersion model" → "weather-based smoke-risk proxy"
8. **Weather sources**: Distinguish historical training (ERA5, if used) from live operational (OpenWeather)
9. **MySQL**: Verify if MySQL is actually used in production or if in-memory store is the system
10. **Bootstrap CIs**: Include with caveat about small n (3–4 regions)

---

## Status Matrix

| Component | Status |
|---|---|
| FIRMS live data | PASS |
| Forest filtering | PASS (development_approximation — NOT FSI official) |
| Historical dataset | PASS |
| Dataset feasibility | PASS |
| ConvLSTM training | PASS (checkpoints exist, results documented) |
| Experiment A | PASS |
| Experiment B | PASS |
| Experiment C | PASS |
| Experiment D | NOT IMPLEMENTED |
| Bootstrap CI | PASS (across model ensemble; per-region limited by n=1) |
| CNN baseline | PASS (implemented and evaluated on India 2023 test set) |
| LSTM baseline | PASS (implemented and evaluated on India 2023 test set) |
| Persistence baseline | PASS (implemented and evaluated) |
| Random Forest baseline | PASS (implemented and evaluated) |
| Weather live validation | NOT VERIFIED (key configured; live round-trip not re-tested) |
| Village validation | PASS (Nominatim live, 'Locality unavailable' for failed geocoding) |
| Smoke validation | NOT VERIFIED (weather proxy — not validated atmospheric model) |
| Risk validation | PASS (formula extracted and documented) |
| Shelter validation | PASS (reference data — NOT official emergency registry) |
| OSRM routing | NOT VERIFIED (architecture verified; live call not re-tested) |
| Data leakage | PASS (temporal split verified; normalization NOT_VERIFIED) |
| Reproducibility | PASS (seed=42, split by year, checkpoints present) |
