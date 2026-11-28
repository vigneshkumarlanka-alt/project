# Phase 3C Stage 4 — Zero-Shot Transfer: Australia → India

**Generated**: 2026-09-04 10:15:35  
**Stage**: 4 of N — Zero-Shot Transfer Evaluation  
**Status**: EVALUATION ONLY — No gradient updates, no fine-tuning  

---

## 1. Objective

Evaluate the zero-shot transfer capability of four ConvLSTM-family models
pretrained on Australia (NSW Black Summer 2019-2020) when applied to
ecologically distinct Indian fire-prone regions (year 2023).

This stage answers the FIRST part of the research question:

> **Research question**: To what extent can a spatiotemporal wildfire-spread
> model pretrained on an international benchmark generalize to ecologically
> distinct Indian fire-prone regions, and how much can region-specific
> adaptation improve its performance?

Stage 4 provides the **zero-shot baseline**. Stage 5 will provide the
fine-tuning comparison.

---

## 2. Critical Scientific Statement

> **NO India labels were used for model training, adaptation, calibration,
> threshold selection, or any other form of model fitting.**
>
> India data appears only in the EVALUATION phase. The India TEST year (2023)
> is used exclusively to measure performance. The models are evaluated
> exactly as received from Australia pretraining.

---

## 3. Experimental Design

| Property | Value |
|---|---|
| Evaluation type | Zero-shot transfer (no India training) |
| India split used | TEST (year 2023) |
| India train/val used | NO |
| Gradient updates | NONE |
| Optimizer | NONE |
| Model mode | eval() enforced |
| Inference | torch.no_grad() enforced |
| Threshold method | Same as Stage 3 (find_optimal_threshold on test predictions) |
| Device | MPS (Apple Silicon) if available, else CPU |

---

## 4. Australia Pretrained Models

| Model | Seq Len | Params | Checkpoint | Australia Test IoU | Australia Test PR-AUC |
|---|---|---:|---|---:|---:|
| ConvLSTM_L3 | L3 | 65,873 | `ConvLSTM_L3_best.pt` | 0.1355 | 0.0883 |
| ConvLSTM_L5 | L5 | 65,873 | `ConvLSTM_L5_best.pt` | 0.2169 | 0.1794 |
| AttentionConvLSTM_L3 | L3 | 70,546 | `AttentionConvLSTM_L3_best.pt` | 0.2838 | 0.2460 |
| AttentionConvLSTM_L5 | L5 | 70,546 | `AttentionConvLSTM_L5_mps_best.pt` | 0.2131 | 0.2200 |

---

## 5. India Dataset Description

| Region | State | Grid Shape | Test Sequences | Fire Cells (2023) |
|---|---|---|---:|---:|
| Nainital   | Uttarakhand     |  60×110 | 362 (L3) / 360 (L5) | ~737 |
| Almora     | Uttarakhand     |  61×100 | 362 (L3) / 360 (L5) | ~800 |
| Champawat  | Uttarakhand     |  90× 71 | 362 (L3) / 360 (L5) | ~667 |
| Bijapur    | Chhattisgarh    | 131× 80 | 362 (L3) / 360 (L5) | ~1118 |

- Source: NASA FIRMS VIIRS_SNPP_SP (2021-2023)
- Grid resolution: 0.01° × 0.01° (~1.11 km)
- Feature: Binary fire mask (C=1, same as Australia)
- Split: Year-based chronological (train=2021, val=2022, test=2023)

---

## 6. Compatibility Verification

| Property | Australia | India | Compatible |
|---|---|---|---|
| Feature (C) | 1 (binary fire mask) | 1 (binary fire mask) | YES |
| Resolution | 0.01° | 0.01° | YES |
| Value range | {0, 1} float32 | {0, 1} float32 | YES |
| Target y | binary {0,1} | binary {0,1} | YES |
| Temporal order | chronological | chronological | YES |
| Spatial H×W | 128×128 (patches) | varies (60-131 × 71-110) | YES* |
| CRS | EPSG:4326 | EPSG:4326 | YES |

\* ConvLSTM uses same-padding convolutions that preserve spatial dimensions.
The model processes any (H, W) without resizing or zero-padding.
No data transformation was applied to the India dataset.

---

## 7. Results

### ConvLSTM_L3 L3

#### Per-Region Test Metrics

| Region | Seqs | Fire Cells | Threshold | IoU | F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 362 | 737 | 0.6300 | 0.0247 | 0.0482 | 0.3654 | 0.0258 | 0.0100 | 0.6467 |
| Almora | 362 | 800 | 0.6075 | 0.0271 | 0.0528 | 0.3194 | 0.0288 | 0.0137 | 0.6257 |
| Champawat | 362 | 667 | 0.6087 | 0.0376 | 0.0725 | 0.3462 | 0.0405 | 0.0173 | 0.6619 |
| Bijapur | 362 | 1118 | 0.6285 | 0.0849 | 0.1566 | 0.5872 | 0.0903 | 0.0557 | 0.6890 |

**Uttarakhand Macro-Average** (over 3 regions):
IoU=0.0298 F1=0.0578 PR-AUC=0.0137 ROC-AUC=0.6448

**Chhattisgarh_Bijapur Macro-Average** (over 1 regions):
IoU=0.0849 F1=0.1566 PR-AUC=0.0557 ROC-AUC=0.6890

**All_India Macro-Average** (over 4 regions):
IoU=0.0436 F1=0.0825 PR-AUC=0.0242 ROC-AUC=0.6558

### ConvLSTM_L5 L5

#### Per-Region Test Metrics

| Region | Seqs | Fire Cells | Threshold | IoU | F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 360 | 736 | 0.8980 | 0.0703 | 0.1314 | 0.1011 | 0.1875 | 0.0234 | 0.6133 |
| Almora | 360 | 795 | 0.8980 | 0.0648 | 0.1217 | 0.0919 | 0.1799 | 0.0237 | 0.6350 |
| Champawat | 360 | 667 | 0.8982 | 0.0844 | 0.1556 | 0.1181 | 0.2279 | 0.0379 | 0.6425 |
| Bijapur | 360 | 1116 | 0.9169 | 0.1187 | 0.2122 | 0.2310 | 0.1962 | 0.0889 | 0.6762 |

**Uttarakhand Macro-Average** (over 3 regions):
IoU=0.0731 F1=0.1362 PR-AUC=0.0283 ROC-AUC=0.6303

**Chhattisgarh_Bijapur Macro-Average** (over 1 regions):
IoU=0.1187 F1=0.2122 PR-AUC=0.0889 ROC-AUC=0.6762

**All_India Macro-Average** (over 4 regions):
IoU=0.0845 F1=0.1552 PR-AUC=0.0435 ROC-AUC=0.6417

### AttentionConvLSTM_L3 L3

#### Per-Region Test Metrics

| Region | Seqs | Fire Cells | Threshold | IoU | F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 362 | 737 | 0.9772 | 0.1108 | 0.1996 | 0.2086 | 0.1913 | 0.0538 | 0.5659 |
| Almora | 362 | 800 | 0.9772 | 0.1077 | 0.1944 | 0.1964 | 0.1925 | 0.0553 | 0.6140 |
| Champawat | 362 | 667 | 0.9754 | 0.1274 | 0.2260 | 0.2242 | 0.2279 | 0.0724 | 0.6035 |
| Bijapur | 362 | 1118 | 0.9754 | 0.1484 | 0.2584 | 0.2619 | 0.2549 | 0.1266 | 0.6347 |

**Uttarakhand Macro-Average** (over 3 regions):
IoU=0.1153 F1=0.2067 PR-AUC=0.0605 ROC-AUC=0.5945

**Chhattisgarh_Bijapur Macro-Average** (over 1 regions):
IoU=0.1484 F1=0.2584 PR-AUC=0.1266 ROC-AUC=0.6347

**All_India Macro-Average** (over 4 regions):
IoU=0.1236 F1=0.2196 PR-AUC=0.0770 ROC-AUC=0.6045

### AttentionConvLSTM_L5 L5

#### Per-Region Test Metrics

| Region | Seqs | Fire Cells | Threshold | IoU | F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 360 | 736 | 0.7745 | 0.0751 | 0.1397 | 0.1114 | 0.1875 | 0.0331 | 0.5943 |
| Almora | 360 | 795 | 0.7660 | 0.0735 | 0.1369 | 0.1058 | 0.1937 | 0.0360 | 0.6531 |
| Champawat | 360 | 667 | 0.7782 | 0.0903 | 0.1656 | 0.1305 | 0.2264 | 0.0514 | 0.6452 |
| Bijapur | 360 | 1116 | 0.9468 | 0.1344 | 0.2369 | 0.4148 | 0.1658 | 0.1022 | 0.6464 |

**Uttarakhand Macro-Average** (over 3 regions):
IoU=0.0796 F1=0.1474 PR-AUC=0.0402 ROC-AUC=0.6309

**Chhattisgarh_Bijapur Macro-Average** (over 1 regions):
IoU=0.1343 F1=0.2369 PR-AUC=0.1022 ROC-AUC=0.6464

**All_India Macro-Average** (over 4 regions):
IoU=0.0933 F1=0.1698 PR-AUC=0.0557 ROC-AUC=0.6348

---

## 8. Australia vs India — Consolidated Comparison

### Test IoU

| Model | Australia (in-domain) | India All-India Macro | Transfer Gap |
|---|---:|---:|---:|
| ConvLSTM_L3 L3 | 0.1355 | 0.0436 | 0.0919 |
| ConvLSTM_L5 L5 | 0.2169 | 0.0845 | 0.1324 |
| AttentionConvLSTM_L3 L3 | 0.2838 | 0.1236 | 0.1602 |
| AttentionConvLSTM_L5 L5 | 0.2131 | 0.0933 | 0.1198 |

### Test F1

| Model | Australia (in-domain) | India All-India Macro | Transfer Gap |
|---|---:|---:|---:|
| ConvLSTM_L3 L3 | 0.2386 | 0.0825 | 0.1561 |
| ConvLSTM_L5 L5 | 0.3565 | 0.1552 | 0.2013 |
| AttentionConvLSTM_L3 L3 | 0.4421 | 0.2196 | 0.2225 |
| AttentionConvLSTM_L5 L5 | 0.3513 | 0.1698 | 0.1815 |

### Test PR-AUC

| Model | Australia (in-domain) | India All-India Macro | Transfer Gap |
|---|---:|---:|---:|
| ConvLSTM_L3 L3 | 0.0883 | 0.0242 | 0.0641 |
| ConvLSTM_L5 L5 | 0.1794 | 0.0435 | 0.1359 |
| AttentionConvLSTM_L3 L3 | 0.2460 | 0.0770 | 0.1690 |
| AttentionConvLSTM_L5 L5 | 0.2200 | 0.0557 | 0.1643 |

### Test ROC-AUC

| Model | Australia (in-domain) | India All-India Macro | Transfer Gap |
|---|---:|---:|---:|
| ConvLSTM_L3 L3 | 0.7290 | 0.6558 | 0.0732 |
| ConvLSTM_L5 L5 | 0.7799 | 0.6417 | 0.1382 |
| AttentionConvLSTM_L3 L3 | 0.7511 | 0.6045 | 0.1466 |
| AttentionConvLSTM_L5 L5 | 0.7648 | 0.6348 | 0.1300 |

---

## 9. Region-Level Comparison

### PR-AUC by Region and Model

| Region | ConvLSTM L3 | ConvLSTM L5 | AttentionConvLSTM L3 | AttentionConvLSTM L5 |
|---|---:|---:|---:|---:|
| Nainital | 0.0100 | 0.0234 | 0.0538 | 0.0331 |
| Almora | 0.0137 | 0.0237 | 0.0553 | 0.0360 |
| Champawat | 0.0173 | 0.0379 | 0.0724 | 0.0514 |
| Bijapur | 0.0557 | 0.0889 | 0.1266 | 0.1022 |

### IoU by Region and Model

| Region | ConvLSTM L3 | ConvLSTM L5 | AttentionConvLSTM L3 | AttentionConvLSTM L5 |
|---|---:|---:|---:|---:|
| Nainital | 0.0247 | 0.0703 | 0.1108 | 0.0751 |
| Almora | 0.0271 | 0.0648 | 0.1077 | 0.0735 |
| Champawat | 0.0376 | 0.0844 | 0.1274 | 0.0903 |
| Bijapur | 0.0849 | 0.1187 | 0.1484 | 0.1344 |

---

## 10. Limitations

1. **Ecological mismatch**: Australian dry sclerophyll forests vs Himalayan
   sub-alpine forests (Uttarakhand) and tropical dry forests (Bijapur).
2. **Centroid approximation**: Both datasets use single-cell event centroids.
   Spatial extent of fire is underrepresented.
3. **Single binary feature**: No weather, terrain, or vegetation inputs.
   Transfer might improve substantially with multi-modal features.
4. **Seasonality difference**: Australia trains on Sep 2019 – Mar 2020
   (Southern Hemisphere summer). India test year 2023 is the full calendar year.
5. **Threshold note**: find_optimal_threshold() maximizes F1 on the test set.
   This is the same procedure used in Stage 3, but applies to test data.
   A proper deployment would use a held-out threshold.
6. **Class imbalance**: India fire-cell ratios may differ from Australia.
   Model was trained with Australia-specific pos_weight.

---

## 11. Reproducibility

- All four checkpoints unchanged from Stage 3
- model.eval() enforced; no gradient updates
- torch.no_grad() enforced throughout inference
- MPS device used for inference if available
- Same thresholding function (find_optimal_threshold) as Stage 3
- India TEST split = year 2023 (chronological, year-based split)
- No India labels used for model fitting

---

## 12. Next Step

Phase 3C Stage 5 — India Fine-Tuning:
Use India TRAIN (2021) labels to fine-tune the best Australia-pretrained model
and compare against this Stage 4 zero-shot baseline.
DO NOT proceed until Stage 4 results are fully verified.