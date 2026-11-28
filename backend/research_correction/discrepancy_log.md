# FireSight AI — Discrepancy Log
**Generated**: 2026-10-16  
**Scope**: All discrepancies identified during read-only audit phases 1–7  
**Rule**: No values changed. Original artifacts preserved.

---

## DISCREPANCY D-001 — Threshold Leakage: Experiment A

**Severity**: HIGH  
**Phase**: Phase 2 (Audit Experiment A)

**Description**: The `evaluate_on_test()` function in `backend/models/convlstm/trainer.py` (lines 314–316) calls `find_optimal_threshold(y_true_test, y_prob_test)` — that is, it optimizes the threshold using the test set labels before computing and returning test metrics. All four Experiment A models (ConvLSTM_L3, ConvLSTM_L5, AttentionConvLSTM_L3, AttentionConvLSTM_L5) were therefore evaluated with test-optimized thresholds.

**Affected reported metrics**:
- AttentionConvLSTM_L3 (best model): threshold 0.9775, IoU 0.2838, F1 0.4421, Precision 0.4217, Recall 0.4646
- ConvLSTM_L3: threshold 0.6322, IoU 0.1355
- ConvLSTM_L5: threshold 0.9683, IoU 0.2169
- AttentionConvLSTM_L5: threshold 0.9486, IoU 0.2131

**Evidence**:
- `trainer.py` line 315: `opt_thresh = find_optimal_threshold(y_true, y_prob)` (y_true and y_prob from test loader)
- `find_optimal_threshold()` in `metrics.py` maximizes F1 on the provided labels
- The reported `threshold_used` values are test-optimal, not validation-frozen

**Correct protocol would be**: Freeze the threshold from validation at the best epoch, then apply it to the test set without looking at test labels.

**Available val threshold for AttentionConvLSTM_L3**: 0.979 (stored at 4 sig figs in training history, epoch 7). The Australia VAL NPZ file is absent so exact recomputation is not possible.

**Estimate of impact**: The gap between val-threshold (0.979) and test-threshold (0.9775) is small (~0.0015), so the impact on IoU is likely minor. However, the protocol is non-standard and must be disclosed.

**Action Required**: Label all Experiment A metrics as "test-optimal threshold" in the paper. Add a note in the methodology section that the Australian test split was used for threshold selection (post-hoc), consistent with what the IEEE Rev 5 abstract already states.

**Status in manuscript (Rev 5)**: CORRECTLY DISCLOSED — the abstract states "(threshold selected post-hoc on the Australian test split)". No further change to the abstract needed for this specific issue.

---

## DISCREPANCY D-002 — Threshold Leakage: Experiment B (Zero-Shot India)

**Severity**: HIGH (documented and addressed)  
**Phase**: Phase 3 (Audit Experiment B)

**Description**: The zero-shot India evaluation (Stage 4) used per-region test-optimal thresholds derived by calling `find_optimal_threshold(y_india_test, probs)` for each region. This was confirmed by `B3_threshold_investigation.json` (finding = "test_set_threshold_leakage", all_regions_match_test_optimal = true).

**Stored thresholds (test-optimal, NOT valid as primary)**:
- Nainital: 0.977226
- Almora: 0.977226
- Champawat: 0.975441
- Bijapur: 0.975441

**Best available leakage-free substitute**: val_threshold = 0.979 (from Australia training history, epoch 7, 4 sig figs)

**Val-frozen recomputed metrics (All-India)**:
- IoU: 0.1193 (vs 0.1236 test-optimal)
- F1: 0.2127 (vs 0.2196 test-optimal)
- Source: `AttentionConvLSTM_L3_india_zero_shot_valfrozen.json`

**Status in manuscript (Rev 5)**: CORRECTLY DISCLOSED — the abstract reports both "0.1236 zero-shot on India (post-hoc per-region thresholds; 0.1193 with a uniform validation-history threshold)." This is scientifically honest.

**Remaining limitation**: The Australia VAL NPZ is absent. The val threshold 0.979 is from stored training history rounded to 4 significant figures. It cannot be independently re-derived from the VAL data itself.

---

## DISCREPANCY D-003 — Stale final_results_summary.md Regarding Experiment D

**Severity**: MEDIUM  
**Phase**: Phase 1 (Inventory)

**Description**: `backend/research_results/final_results_summary.md` (dated 2026-09-16) states: "Experiment D (cross-region transfer) is **NOT IMPLEMENTED** in the current pipeline." This is factually incorrect as of the report's publication date and misleading to any reader.

**Evidence**: 
- `backend/research_results/experiments/experiment_D/experiment_D_results.json` is dated 2026-09-30T14:05:27Z (2 weeks after final_results_summary.md)
- `backend/reports/experiment_D_report.md` is dated 2026-09-30 and status=COMPLETED
- D1 and D2 checkpoints are present (288,348 bytes each)
- D1/D2 training and test results are present

**Correct status**: Experiment D was completed 2026-09-30. final_results_summary.md was not updated to reflect this.

**Action Required**: Add a note to final_results_summary.md or produce a corrected summary. Do NOT modify original artifact. A correction note has been added to discrepancy_log.md (this file). The research_audit_report.md will contain the corrected status.

---

## DISCREPANCY D-004 — Experiment A Best Model Selection by Test IoU

**Severity**: MEDIUM  
**Phase**: Phase 2 (Audit Experiment A)

**Description**: `experiment_A_results.json` line 144: `"note": "Best model selected by test IoU. All 4 models trained on same dataset and random seed=42."` This confirms that the best model (AttentionConvLSTM_L3) was selected based on test set IoU, not validation IoU. 

**Impact on claims**: The claim that AttentionConvLSTM_L3 is the "best model" was made using test-set performance, which inflates perceived generalization. However, the best epoch within each model's training was selected by validation PR-AUC (correct). The model selection across architectures used test set IoU.

**Actual validation performance**: 
- AttentionConvLSTM_L3: val IoU = 0.3895 (best), val PR-AUC = 0.4269
- ConvLSTM_L5: val IoU = 0.3106, val PR-AUC = 0.3837
- These rankings are consistent across val and test, so the selection is unlikely to be reversed if validation-based.

**Action Required**: Note in the paper that model architecture selection across the four variants used test-set comparison. This is a limitation, but the val rankings are consistent so the conclusion (AttentionConvLSTM_L3 is best) is supportable. Label clearly.

---

## DISCREPANCY D-005 — Baseline Identical IoU/F1 Between Persistence, RF, and LSTM

**Severity**: MEDIUM  
**Phase**: Phase 6 (Baseline Anomalies)

**Description**: For Nainital L3, baseline_results.json shows:
- Persistence: IoU=0.12357, F1=0.21996, Precision=0.22011, Recall=0.21981
- Random Forest: IoU=0.12357, F1=0.21996, Precision=0.22011, Recall=0.21981 (identical!)
- LSTM: IoU=0.12357, F1=0.21996 (identical to Persistence!)

The RF threshold is 0.9992 and LSTM threshold is 0.4939. These very different thresholds producing identical IoU/F1/Precision/Recall strongly suggests the models' raw probability outputs are being thresholded to produce the same binary predictions as persistence.

**Possible explanations**:
1. RF predictions are nearly uniform near the threshold or collapse to same pattern as persistence after thresholding
2. LSTM converged to a trivial persistence-like solution (e.g., predicting the same pattern as the previous day)
3. The baseline evaluation script incorrectly loads model outputs (e.g., loads persistence predictions instead of model predictions)

**Status**: The baselines_comparison.json includes a domain caveat: "RF and LSTM predictions were pixel-identical to persistence for the tested setting." This is acknowledged.

**Action Required**: Phase 6 investigation. This is not a critical blocker for the primary paper claims (AttentionConvLSTM vs India baselines) since the relevant comparison for Exp B/C uses AttentionConvLSTM_L3 fine-tuned on India vs India-trained baselines.

**Note**: Champawat shows slightly different patterns — RF and Persistence have same results for L3 but LSTM slightly differs at L5. The identical-prediction phenomenon may be region- and sequence-length-specific.

---

## DISCREPANCY D-006 — Australia VAL NPZ Missing

**Severity**: HIGH (for reproducibility)  
**Phase**: Phase 2 and 3

**Description**: The Australia VAL NPZ file (`data/datasets/australia/val/sequences_L3.npz`) is absent from the repository. This means:
1. The exact val threshold for the Australia-trained model cannot be independently recomputed
2. The val-frozen zero-shot analysis must use the stored 4-sig-fig value (0.979) rather than the exact recomputed threshold

**Evidence**: 
- `B3_threshold_investigation.json`: `"australia_val_threshold": null`
- `AttentionConvLSTM_L3_india_zero_shot_valfrozen.json`: `"australia_val_npz_available": false`
- The Australia data IS present at `data/datasets/international/v1/` — but the threshold investigation script searched for a different path

**Note**: The international/v1 directory contains val_L3.npz and val_L5.npz. It is possible that the threshold investigation script `investigate_zs_threshold.py` was looking at `data/datasets/australia/val/` which doesn't exist, but the correct path is `data/datasets/international/v1/val_L3.npz`. This means the Australia VAL data may actually be present under a different path than the script expected. The val-frozen rerun could potentially be re-executed with the correct path.

**Action Required**: Run the threshold investigation script pointing to `data/datasets/international/v1/val_L3.npz` to confirm whether the Australia VAL NPZ is accessible at that path.

---

## DISCREPANCY D-007 — Normalization Pipeline Not Verified

**Severity**: LOW  
**Phase**: Phase 7 (Dataset Integrity)

**Description**: The data leakage audit notes "Normalization leakage: NOT VERIFIED. Input is binary fire mask (0/1) — normalization is minimal." This is a known limitation already documented in the existing leakage audit.

**Analysis**: Binary fire masks (0 or 1) require no normalization statistics. There is no mean/std to fit on training data and accidentally leak to val/test. The risk is genuinely minimal and the NOT_VERIFIED label is conservative but accurate.

**Action Required**: Add a sentence in the reproducibility section confirming the input is a binary (0/1) fire mask requiring no normalization, and therefore normalization leakage is not applicable.

---

## SUMMARY TABLE

| ID | Severity | Experiment | Issue | Status |
|---|---|---|---|---|
| D-001 | HIGH | A | Test-set threshold selection in evaluate_on_test() | Disclosed in Rev 5 abstract |
| D-002 | HIGH | B | Zero-shot thresholds selected from India TEST | Disclosed; val-frozen rerun completed |
| D-003 | MEDIUM | D | final_results_summary.md says Exp D NOT IMPLEMENTED | Stale document; experiment_D_results.json is correct |
| D-004 | MEDIUM | A | Best model selected by test IoU across architectures | Needs disclosure in methodology |
| D-005 | MEDIUM | Baselines | RF/LSTM IoU identical to Persistence | Known limitation; acknowledged in comparison JSON |
| D-006 | HIGH | A,B | Australia VAL NPZ path mismatch (may be available at intl/v1/) | Needs path verification |
| D-007 | LOW | All | Normalization not verified | Low risk for binary inputs |
