# FireSight AI — Reproducibility README
**Generated**: 2026-10-16  
**Purpose**: Complete reproducibility guide for all four experiment groups

---

## Prerequisites

```bash
cd backend/
pip install -r requirements.txt
# Required: torch, numpy, scikit-learn, scipy (see requirements.txt)
```

**Recommended**: Python 3.9+, CPU or MPS (Apple Silicon) supported. GPU optional.

---

## 1. Dataset

The research dataset is **not included** in the repository (file size limits).  
All datasets must be reconstructed from NASA FIRMS VIIRS_SNPP_SP data:

- **Australia (NSW Black Summer)**: 2019-09-01 to 2020-03-31
- **India (4 districts)**: 2021-01-01 to 2023-12-31 (train/val/test by year)
  - Nainital, Almora, Champawat (Uttarakhand)
  - Bijapur (Chhattisgarh)

The following dataset files ARE present in this repository (already built):
- `backend/data/datasets/international/v1/` — Australia train/val/test NPZ + metadata
- `backend/data/datasets/v1/{Nainital,Almora,Champawat,Bijapur}/{train,val,test}/` — India NPZ

### Data Construction Scripts
```bash
# Australia dataset
python scripts/build_dataset.py
# India districts
python scripts/build_international_dataset.py
```

### Dataset Manifest

| Region | Source | Period | Train N | Val N | Test N | Split |
|---|---|---|---|---|---|---|
| Australia NSW | VIIRS_SNPP_SP | 2019-09 to 2020-03 | 1,428 seq | 336 seq | 684 seq | Seasonal split |
| Nainital | VIIRS_SNPP_SP | 2021-2023 | by year | by year | 362 seq | 2021/2022/2023 |
| Almora | VIIRS_SNPP_SP | 2021-2023 | by year | by year | 362 seq | 2021/2022/2023 |
| Champawat | VIIRS_SNPP_SP | 2021-2023 | by year | by year | 362 seq | 2021/2022/2023 |
| Bijapur | VIIRS_SNPP_SP | 2021-2023 | by year | by year | 362 seq | 2021/2022/2023 |

Sequences are 3-frame (L=3) or 5-frame (L=5) sliding windows of daily 0.01° binary fire masks.  
Spatial patches: 128×128 pixels (≈1.28° × 1.28° at 0.01° resolution).

---

## 2. Experiment A — Australia Pretraining

### Run
```bash
cd backend/
python scripts/train_australia_convlstm.py --seq-len 3 5 --max-epochs 50 --seed 42
```

### Configuration
- Model: ConvLSTM and AttentionConvLSTM (2 variants × 2 seq lengths = 4 experiments)
- Optimizer: Adam, lr=5e-4, weight_decay=1e-4
- Loss: BCEWithLogitsLoss(pos_weight=min(raw_ratio, 200))
- Early stopping: val PR-AUC, patience=7
- Seed: 42

### Checkpoints (pre-existing, DO NOT overwrite)
- `models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt` (288,496 bytes)
- `models/convlstm/checkpoints/ConvLSTM_L3_best.pt` (266,753 bytes)
- etc.

### ⚠️ Threshold Disclosure
The reported test metrics in `experiments/convlstm/all_experiments_results.json` use **test-optimal thresholds** (selected by `find_optimal_threshold(y_test, probs_test)`). This is disclosed in the IEEE Rev 5 abstract and methodology section. The val threshold at best epoch is stored in training history (e.g., 0.979 for AttentionConvLSTM_L3 at epoch 7).

### Results (original, test-optimal threshold)
| Model | L | Test IoU | Test F1 | Threshold Source |
|---|---|---|---|---|
| AttentionConvLSTM | 3 | **0.2838** | **0.4421** | test-optimal (0.9775) |
| ConvLSTM | 5 | 0.2169 | 0.3565 | test-optimal (0.9683) |
| AttentionConvLSTM | 5 | 0.2131 | 0.3513 | test-optimal (0.9486) |
| ConvLSTM | 3 | 0.1355 | 0.2386 | test-optimal (0.6322) |

---

## 3. Experiment B — Zero-Shot India Transfer

### Run
```bash
cd backend/
# Already completed — results in experiments/convlstm/zero_shot_india/
# To rerun val-frozen evaluation:
python scripts/rerun_zs_valfrozen.py
```

### ⚠️ Threshold Disclosure
The original Stage 4 zero-shot results used per-region **test-optimal** thresholds (confirmed by `B3_threshold_investigation.json`). The leakage-free result uses val-frozen threshold 0.979.

### Results
| Setting | All-India Macro IoU | Threshold | Leakage Status |
|---|---|---|---|
| Test-optimal (original Stage 4) | 0.1236 | per-region test-optimal | LEAKAGE — diagnostic only |
| Val-frozen (leakage-free PRIMARY) | **0.1193** | 0.979 (Aus VAL, ep 7, 4 sig figs) | PASS |

---

## 4. Experiment C — India Fine-Tuning

### Run
```bash
cd backend/
# Already completed — results in experiments/convlstm/india_finetuning/
# To rerun fine-tuning:
python scripts/phase3c/india_finetuning.py  # (if script exists)
```

### Threshold Protocol (CORRECT)
Threshold frozen from India VAL 2022 at best epoch per region.  
No test-set labels used for threshold selection.

### Results (val-frozen threshold, leakage-free)
| Region | FT IoU | ZS IoU (val-frozen) | Δ IoU |
|---|---|---|---|
| Nainital | 0.1111 | 0.1062 | +0.0049 |
| Almora | 0.1097 | 0.1046 | +0.0052 |
| Champawat | 0.1374 | 0.1195 | +0.0179 |
| Bijapur | 0.1531 | 0.1469 | +0.0062 |
| **All India macro** | **0.1278** | **0.1193** | **+0.0085** |

---

## 5. Experiment D — Cross-Region Transfer

### Status: COMPLETED (2026-09-30)

> [!NOTE]
> `final_results_summary.md` (dated 2026-09-16) incorrectly states Exp D is NOT IMPLEMENTED.  
> The correct source of truth is `experiment_D_results.json` (dated 2026-09-30).

### Run
```bash
cd backend/
# Already completed — results in experiments/convlstm/cross_region/
python scripts/evaluate_experiment_d.py  # for verification only
```

### Threshold Protocol (CORRECT)
D1: threshold frozen from Uttarakhand SOURCE VAL 2022 → primary threshold = 0.965371  
D2: threshold frozen from Bijapur SOURCE VAL 2022 → primary threshold = 0.955031  

### Results

**D1 (Uttarakhand → Bijapur)**
| Metric | Value |
|---|---|
| IoU | 0.1636 |
| F1 | 0.2812 |
| Precision | 0.2870 |
| Recall | 0.2755 |
| PR-AUC | 0.1348 |
| ROC-AUC | 0.6660 |
| Best epoch | 5/12 |

**D2 (Bijapur → Uttarakhand)**
| Metric | Value |
|---|---|
| Pooled IoU | 0.1189 |
| Macro IoU | 0.1196 |
| Pooled F1 | 0.2125 |
| Macro F1 | 0.2135 |
| PR-AUC | 0.0628 |
| ROC-AUC | 0.6627 |
| Best epoch | 30/30 |

---

## 6. Baselines

### Run
```bash
cd backend/
python scripts/train_baselines.py  # trains CNN, LSTM, RF, Persistence
python scripts/verify_baselines.py  # verifies results
```

### Key Limitation
For Nainital, Almora (L3): Persistence, Random Forest, and LSTM produce **identical IoU/F1**. This is likely due to high-threshold thresholding collapsing RF and LSTM predictions to the same pattern as the previous-day mask. See `discrepancy_log.md` D-005.

### Results (All-India macro, L3)
| Model | Macro IoU | Macro F1 | PR-AUC |
|---|---|---|---|
| Persistence | **0.1422** | 0.2486 | 0.0629 |
| Random Forest | **0.1422** | 0.2486 | 0.0821 |
| CNN | 0.1411 | 0.2468 | 0.0849 |
| LSTM | **0.1422** | 0.2486 | 0.0828 |

> Persistence outperforms AttentionConvLSTM zero-shot (0.1193 val-frozen) and fine-tuned (0.1278). This is an honest finding and is reported as such in the manuscript.

---

## 7. Verifying Results

```bash
# Verify Experiment D results
python scripts/phase_d_verify.py

# Verify baselines
python scripts/verify_baselines.py

# Audit baselines (phase 6)
python scripts/audit_baselines.py
```

---

## 8. Secrets and API Keys

> [!CAUTION]
> `backend/.env` contains real NASA FIRMS and OpenWeather API keys.  
> Never commit this file. Use `backend/.env.example` for documentation.  
> Verify `.gitignore` excludes `.env`.

---

## 9. Random Seed and Determinism

- All experiments use `seed=42`
- Seeds set via `set_seed(42)` in `trainer.py` before each experiment
- CPU and MPS results may differ slightly (AttentionConvLSTM_L5 original ran on MPS, re-evaluation on CPU shows minor floating-point differences)
- Results are deterministic on the same hardware/OS combination

---

## 10. Data Leakage Status

| Check | Status |
|---|---|
| Temporal split (2021/2022/2023) | PASS |
| Train-test overlap | PASS (0 violations) |
| Threshold — Exp A | DISCLOSED: test-optimal, not val-frozen |
| Threshold — Exp B (original) | DISCLOSED: test-optimal, val-frozen alternate provided |
| Threshold — Exp C | PASS: val-frozen per region |
| Threshold — Exp D | PASS: source-val-frozen |
| Spatial leakage | PASS: geographically disjoint regions |
| Normalization | LOW RISK: binary (0/1) inputs require no normalization stats |
| Target leakage | PASS: next-day mask used as label, not in input |
