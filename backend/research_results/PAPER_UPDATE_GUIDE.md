# PAPER UPDATE GUIDE — FireSight AI IEEE Paper
Generated: 2026-09-16T12:41:42.258655

This guide tells you exactly which sections to update, what the old values were, and what the new verified values are.

---

## SECTION: ABSTRACT / INTRODUCTION

### TBD: Dataset size
**Old**: "TBD / pending"  
**New**: 47,879 total VIIRS detections (Uttarakhand: 30,421 + Chhattisgarh: 17,458); 8,477 fire-event clusters; 793 usable 3-day training sequences

### TBD: Model performance
**Old**: "TBD"  
**New**: AttentionConvLSTM_L3 achieves IoU=0.2838 on Australia international test set; zero-shot India IoU=0.1236 (All India); fine-tuned India IoU=0.1278 (All India, +3.4% over zero-shot)

---

## SECTION: TABLE IV — DATASET FEASIBILITY

Replace entirely with values from `tables/TABLE_IV_dataset_feasibility.csv`:

| Metric | Uttarakhand | Chhattisgarh/Bijapur |
|---|---|---|
| Total detections | 30,421 | 17,458 |
| Unique fire-event clusters | 5,590 | 2,887 |
| Events ≥ 3 days | 558 | 309 |
| Events ≥ 5 days | 134 | 64 |
| Mean event duration (days) | 1.47 | 1.48 |
| Median event duration (days) | 1 | 1 |
| Max event duration (days) | 32 | 23 |
| Usable 3-day sequences | 541 | 252 |
| Usable 5-day sequences | 361 | 164 |

**Source type**: OBSERVED from actual FIRMS VIIRS_SNPP_SP data (2021–2023)

---

## SECTION: EXPERIMENT A — INTERNATIONAL BASELINE

**Model**: AttentionConvLSTM_L3 | **Dataset**: Australia NSW Black Summer 2019-2020

| Metric | Value |
|---|---|
| IoU (test) | 0.2838 |
| F1 (test) | 0.4421 |
| Precision (test) | 0.4217 |
| Recall (test) | 0.4646 |
| ROC-AUC | 0.7511 |
| PR-AUC | 0.2460 |
| n_positives in test | 226 |
| n_total test pixels | 11,206,656 |
| Training time | 1753.4 s |
| Best epoch | 7 of 14 |

All 4 models trained — see `experiments/experiment_A/experiment_A_results.csv` for complete table.

---

## SECTION: EXPERIMENT B — ZERO-SHOT INDIA

| Region | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Uttarakhand (macro, 3 regions) | 0.1153 | 0.2067 | 0.2097 | 0.2039 |
| Chhattisgarh/Bijapur | 0.1484 | 0.2584 | 0.2619 | 0.2549 |
| All India (macro, 4 regions) | 0.1236 | 0.2196 | 0.2228 | 0.2167 |

Bootstrap CI (all India IoU, 4 regions): [0.1093, 0.1390]  
⚠ Wide CI due to n=4 regions — interpret with caution

---

## SECTION: EXPERIMENT C — INDIA FINE-TUNING

| Region | ZS IoU | FT IoU | Δ IoU | Δ % |
|---|---|---|---|---|
| Uttarakhand (macro) | 0.1153 | 0.1194 | +0.0041 | +3.54% |
| Chhattisgarh/Bijapur | 0.1484 | 0.1531 | +0.0047 | +3.19% |
| All India (macro) | 0.1236 | 0.1278 | +0.0042 | +3.44% |

---

## SECTION: EXPERIMENT D — CROSS-REGION TRANSFER

**RECOMMENDED TEXT**:
> "Experiment D — cross-region transfer experiments (training on Uttarakhand and evaluating on Chhattisgarh/Bijapur, and vice versa) — constitutes future work and was not executed in the current study period due to computational and data-pipeline scope. The cross-domain transfer characteristics are partially evidenced by the zero-shot Australia-to-India results (Experiment B), which demonstrate transferability across significantly different fire ecologies."

Do NOT publish any D1 or D2 IoU values — they do not exist.

---

## SECTION: LIVE PIPELINE VALIDATION

Replace with:
> "The live FireSight AI pipeline was validated on 2026-09-15, processing 39 raw NASA FIRMS VIIRS detections. All 39 records passed India boundary validation; 28 (71.8%) were located within the North India monitoring region. Of these, 17 (60.7%) passed the development forest-region qualification layer and 11 (39.3%) were rejected as non-forest detections. Spatiotemporal clustering (DBSCAN, ε=5 km / 2 days) consolidated 17 forest-qualified detections into 10 grouped hotspot events."

---

## SECTION: DISCREPANCIES TO CORRECT IN PAPER

### A. Historical weather source
- **Paper says**: ERA5  
- **Live system uses**: OpenWeather API  
- **Action**: Add clarification: "Historical training data used ERA5 reanalysis [citation]; the live operational system uses OpenWeather current conditions API for real-time risk assessment."

### B. Forest filter
- **Paper says**: FSI-aligned forest boundaries  
- **Actual**: development_approximation (27 hand-crafted polygons, ±5–15km boundary accuracy)  
- **Action**: Change to "development forest-region qualification layer" with FSI integration as future work.

### C. Shelters
- **Paper says**: Emergency shelters  
- **Actual**: Reference/demo data  
- **Action**: Label as "reference shelter data" with note that official shelter registry integration is future work.

### D. Smoke model
- **Paper says**: Atmospheric smoke dispersion model  
- **Actual**: Weather-based proxy using wind speed, humidity  
- **Action**: Change to "weather-based smoke-risk proxy"

### E. Experiment D
- **Paper says**: Results pending  
- **Actual**: Not implemented  
- **Action**: Report as future work (see above)

### F. MySQL database
- **Paper says**: MySQL  
- **Actual**: Not verified in current codebase (may be in-memory store)  
- **Action**: Verify actual storage mechanism before publishing

---

*End of Paper Update Guide*
