# FireSight AI — Artifact Inventory
**Generated**: 2026-10-16  
**Phase**: 1 — Read-only inventory (no files modified)  
**Auditor note**: All original artifacts preserved. The research_correction directory contains only new correction outputs.

---

## EXPERIMENT A — Australia Pretraining

| Artifact | Path | Status |
|---|---|---|
| Training script | `backend/scripts/train_australia_convlstm.py` | PRESENT |
| Trainer module | `backend/models/convlstm/trainer.py` | PRESENT |
| AttentionConvLSTM_L3 checkpoint | `backend/models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt` | PRESENT (288,496 bytes) |
| AttentionConvLSTM_L5 checkpoint | `backend/models/convlstm/checkpoints/AttentionConvLSTM_L5_best.pt` | PRESENT (288,496 bytes) |
| ConvLSTM_L3 checkpoint | `backend/models/convlstm/checkpoints/ConvLSTM_L3_best.pt` | PRESENT (266,753 bytes) |
| ConvLSTM_L5 checkpoint | `backend/models/convlstm/checkpoints/ConvLSTM_L5_best.pt` | PRESENT (266,753 bytes) |
| AttentionConvLSTM_L3 train result | `backend/models/convlstm/checkpoints/AttentionConvLSTM_L3_train_result.json` | PRESENT |
| All experiments results | `backend/experiments/convlstm/all_experiments_results.json` | PRESENT |
| Experiment A JSON | `backend/research_results/experiments/experiment_A/experiment_A_results.json` | PRESENT |
| Australia dataset (international/v1) | `backend/data/datasets/international/v1/` | PRESENT (train/val/test NPZ + metadata) |
| **Australia VAL NPZ** (for threshold recompute) | `backend/data/datasets/australia/val/sequences_L3.npz` | **ABSENT — CRITICAL LIMITATION** |

### Experiment A Key Finding
The `evaluate_on_test()` function in `trainer.py` (lines 314-316) calls `find_optimal_threshold(y_true, y_prob)` using the **test set labels** before returning metrics. The reported threshold 0.9775388836860657 for AttentionConvLSTM_L3 was therefore optimized on the test set, not frozen from validation. The val threshold at best epoch 7 is stored as 0.979 in training history (4 sig figs). The Australia VAL NPZ is not present at any expected path — recomputation at higher precision is not currently possible.

---

## EXPERIMENT B — Zero-Shot India Transfer

| Artifact | Path | Status |
|---|---|---|
| Stage 4 zero-shot results | `backend/experiments/convlstm/zero_shot_india/AttentionConvLSTM_L3_india_zero_shot.json` | PRESENT |
| Val-frozen re-evaluation | `backend/experiments/convlstm/zero_shot_india/AttentionConvLSTM_L3_india_zero_shot_valfrozen.json` | PRESENT |
| Threshold investigation | `backend/experiments/convlstm/zero_shot_india/B3_threshold_investigation.json` | PRESENT |
| Stage 4 combined results | `backend/experiments/convlstm/zero_shot_india/stage4_zero_shot_results.json` | PRESENT |
| Experiment B JSON | `backend/research_results/experiments/experiment_B/experiment_B_results.json` | PRESENT |
| India test datasets (per region) | `backend/data/datasets/v1/{region}/test/sequences_L3.npz` | PRESENT (4 regions) |

### Experiment B Key Finding
`B3_threshold_investigation.json` confirms: finding = "test_set_threshold_leakage". The stored thresholds (0.977226, 0.975441) were derived from `find_optimal_threshold` called on India TEST data, NOT a frozen Australia-VAL threshold. The Australia VAL NPZ is absent; the best available substitute is the stored val_threshold=0.979 from training history (epoch 7). The val-frozen rerun produces All-India macro IoU = 0.1193 (vs 0.1236 test-optimal). Both values are documented.

---

## EXPERIMENT C — India Fine-Tuning

| Artifact | Path | Status |
|---|---|---|
| Stage 5 finetuning results | `backend/experiments/convlstm/india_finetuning/stage5_india_finetuning_results.json` | PRESENT |
| Per-region checkpoints (L3) | `backend/experiments/convlstm/india_finetuning/AttentionConvLSTM_L3_{region}_india_ft_best.pt` | PRESENT (4 regions) |
| Per-region train results (L3) | `backend/experiments/convlstm/india_finetuning/AttentionConvLSTM_L3_{region}_india_ft_train_result.json` | PRESENT (4 regions) |
| Per-region ft result JSONs (L3) | `backend/experiments/convlstm/india_finetuning/AttentionConvLSTM_L3_{region}_india_ft_result.json` | PRESENT (4 regions) |
| Experiment C JSON | `backend/research_results/experiments/experiment_C/experiment_C_results.json` | PRESENT |

### Experiment C Key Finding
Threshold protocol: "PRIMARY: frozen from India VAL (2022) predictions at best epoch." This is the correct protocol — threshold selected from VAL, NOT TEST. No leakage issue in Exp C threshold selection.

---

## EXPERIMENT D — Cross-Region Transfer

| Artifact | Path | Status |
|---|---|---|
| D1 checkpoint | `backend/experiments/convlstm/cross_region/D1_UK_to_Bijapur_best.pt` | PRESENT (288,348 bytes) |
| D2 checkpoint | `backend/experiments/convlstm/cross_region/D2_Bijapur_to_UK_best.pt` | PRESENT (288,348 bytes) |
| D1 test result | `backend/experiments/convlstm/cross_region/D1_UK_to_Bijapur_test_result.json` | PRESENT |
| D2 test result | `backend/experiments/convlstm/cross_region/D2_Bijapur_to_UK_test_result.json` | PRESENT |
| D1/D2 verify results | `backend/experiments/convlstm/cross_region/{D1,D2}_verify_result.json` | PRESENT |
| Experiment D summary | `backend/experiments/convlstm/cross_region/experiment_D_summary.json` | PRESENT |
| Experiment D report | `backend/reports/experiment_D_report.md` | PRESENT |
| Experiment D run log | `backend/experiment_d_run.log` | PRESENT (39,502 bytes) |
| Experiment D JSON | `backend/research_results/experiments/experiment_D/experiment_D_results.json` | PRESENT (dated 2026-09-30) |

### Experiment D Key Finding
experiment_D_results.json shows status=COMPLETED, generated 2026-09-30T14:05:27Z. This contradicts final_results_summary.md (dated 2026-09-16) which says "NOT IMPLEMENTED." The final_results_summary.md is STALE. The correct source of truth for Exp D is: experiment_D_results.json, experiment_D_report.md, and the per-experiment JSONs in cross_region/.

---

## BASELINES

| Artifact | Path | Status |
|---|---|---|
| Baseline results | `backend/experiments/baselines/baseline_results.json` | PRESENT (850 lines) |
| Baselines comparison | `backend/research_results/experiments/baselines_comparison.json` | PRESENT |
| CNN models | `backend/models/baselines/cnn_{region}_L{3,5}.pt` | PRESENT (8 files) |
| LSTM models | `backend/models/baselines/lstm_{region}_L{3,5}.pt` | PRESENT (8 files) |
| RF models | `backend/models/baselines/rf_global_L{3,5}.pkl` | PRESENT (2 files) |

### Baseline Key Finding
baselines_comparison.json contains a domain caveat: "Baseline models (CNN, LSTM, RF, Persistence) were trained and evaluated on India regions (2021 train, 2023 test). ConvLSTM/AttentionConvLSTM were trained on Australia. Direct comparison is inappropriate." Individual baseline results in baseline_results.json show per-region metrics. The claim that "RF and LSTM predictions were pixel-identical to persistence" needs further investigation (Phase 6 of audit). Per-region numbers in baseline_results.json show nearly identical IoU for Persistence vs RF vs LSTM in Nainital (L3): all 0.12357. The CNN results differ slightly, confirming some prediction diversity.

---

## MANUSCRIPT

| Artifact | Path | Status |
|---|---|---|
| IEEE LaTeX (current, Rev 5) | `backend/reports/firesight_ieee.tex` | PRESENT (916 lines) |
| IEEE LaTeX (original backup, Rev 4) | `backend/reports/firesight_ieee_original_backup.tex` | PRESENT |

### Manuscript Key Finding
The abstract (Rev 5) already correctly discloses: threshold selected "post-hoc on the Australian test split" and val-frozen ZS IoU = 0.1193. The manuscript appears to reflect the corrected understanding from the B3 threshold investigation. The abstract also correctly reports Experiment D (D1 IoU 0.1636, D2 macro IoU 0.1196) and notes persistence outperforms fine-tuning (0.1422 vs 0.1278).

---

## SECRETS CHECK

> [!CAUTION]
> `backend/.env` contains real API credentials: FIRMS_MAP_KEY and OPENWEATHER_API_KEY. These must NOT be committed to any public repository or included in shareable artifacts. Verify `.gitignore` excludes `.env` before any push.
