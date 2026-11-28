# FireSight AI — Data Leakage Audit

## Result: PASS (with qualifications)

### 1. Temporal Split Leakage
**Status: PASS**

Data split by calendar year:
- Train: 2021
- Val: 2022  
- Test: 2023

Verified via `verification_data.json`: `target_gap_violations = 0`

No temporal overlap between splits.

### 2. Train-Test Overlap
**Status: PASS**

The DBSCAN-clustered fire events are indexed by calendar date. Year-based splitting ensures no event spans the train/test boundary (events have mean duration 1.47–1.48 days — far shorter than the year boundary gap).

### 3. Threshold Leakage
**Status: PASS**

The PRIMARY threshold (used for all final binary metrics) is frozen from India VAL (2022) predictions at the best epoch. The test set (2023) is never used for threshold selection.

A SECONDARY (test-optimal) threshold was computed post-hoc for scientific transparency and is clearly labeled DIAGNOSTIC ONLY in all result files. It is NOT used for primary IoU/F1/Precision/Recall claims.

### 4. Spatial Leakage
**Status: PASS**

Regions are spatially disjoint:
- Nainital, Almora, Champawat: Uttarakhand Kumaon division
- Bijapur: Chhattisgarh Bastar division (~1,100 km south)

### 5. Normalization Leakage
**Status: NOT VERIFIED**

The input feature is a binary fire mask (0.0 / 1.0). Standard normalization is minimal for binary inputs. However, the normalization pipeline was not explicitly audited in available result files. Recommend: verify in `app/services/dataset/` code that any normalization statistics are fit on TRAIN only.

### 6. Weather Leakage
**Status: NOT APPLICABLE**

Weather data is NOT used as a model training feature. Only the binary fire mask is used. Weather is used in the live operational system (risk, smoke) but not in ConvLSTM training.

### 7. Target Leakage
**Status: PASS**

The next-day fire mask is the prediction target. The current-day mask (and T-2, T-1 for L3 models) is used as input. The target (next day) is not included in the input sequence.

---

## Summary

| Check | Status |
|---|---|
| Temporal split | PASS |
| Train-test overlap | PASS (0 violations) |
| Threshold leakage | PASS |
| Spatial leakage | PASS |
| Normalization | NOT VERIFIED |
| Weather leakage | NOT APPLICABLE |
| Target leakage | PASS |

**Overall**: PASS with normalization pipeline NOT VERIFIED
