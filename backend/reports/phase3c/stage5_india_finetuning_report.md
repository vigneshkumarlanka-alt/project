# Phase 3C Stage 5 — India Fine-Tuning Report

**Generated**: 2026-09-04 11:31:56
**Stage**: 5 of N — Region-Specific Adaptation

---

## 1. Objective

Quantify how much region-specific fine-tuning on India TRAIN (2021) improves
zero-shot transfer performance (Stage 4) when evaluated on India TEST (2023).

---

## 2. Critical Scientific Statement

> **India TEST (2023) was used ONLY for final evaluation.**
> It was never used for training, early stopping, model selection,
> threshold selection, normalization fitting, or any other form of model fitting.

### Threshold Protocol

| Label | Source | Use |
|---|---|---|
| **PRIMARY (frozen val threshold)** | India VAL (2022) predictions at best epoch | **All final binary metrics** |
| SECONDARY (test-optimal, diagnostic) | India TEST (2023) predictions | Diagnostic only — never used for primary claims |

---

## 3. Fine-Tuning Configuration

| Parameter | Value | vs Stage 3 |
|---|---|---|
| Learning rate | 5e-05 | 10× lower (Stage 3: 5e-4) |
| Weight decay | 0.0001 | unchanged |
| pos_weight cap | 200.0 | unchanged |
| Batch size | 8 | unchanged |
| Max epochs | 30 | reduced from 50 |
| Patience | 7 | unchanged |
| Loss | BCEWithLogitsLoss | unchanged |
| Optimizer | Adam | unchanged |
| Scheduler | CosineAnnealingLR | unchanged |
| Gradient clip | max_norm=1.0 | unchanged |
| Seed | 42 | unchanged |
| Fine-tuning scope | Full model (all layers) | — |

---

## 4. Results by Model and Region

### PRIMARY metrics (frozen VAL threshold)

#### ConvLSTM_L3 L3

| Region | Val Thresh | IoU | F1 | PR-AUC | ROC-AUC | Best Ep | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 0.6232 | 0.0246 | 0.0481 | 0.0100 | 0.6468 | 1/8 | 37 |
| Almora | 0.6253 | 0.0229 | 0.0448 | 0.0137 | 0.6258 | 1/8 | 34 |
| Champawat | 0.6244 | 0.0356 | 0.0688 | 0.0172 | 0.6621 | 1/8 | 36 |
| Bijapur | 0.6211 | 0.0844 | 0.1557 | 0.0558 | 0.6891 | 1/8 | 70 |

#### ConvLSTM_L5 L5

| Region | Val Thresh | IoU | F1 | PR-AUC | ROC-AUC | Best Ep | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 0.7937 | 0.0953 | 0.1740 | 0.0353 | 0.6340 | 30/30 | 263 |
| Almora | 0.8573 | 0.0888 | 0.1631 | 0.0378 | 0.6390 | 30/30 | 253 |
| Champawat | 0.8319 | 0.1126 | 0.2025 | 0.0542 | 0.6568 | 26/30 | 279 |
| Bijapur | 0.8655 | 0.1281 | 0.2271 | 0.1103 | 0.6971 | 18/25 | 413 |

#### AttentionConvLSTM_L3 L3

| Region | Val Thresh | IoU | F1 | PR-AUC | ROC-AUC | Best Ep | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 0.9438 | 0.1111 | 0.2000 | 0.0555 | 0.6567 | 28/30 | 197 |
| Almora | 0.9395 | 0.1097 | 0.1978 | 0.0562 | 0.6550 | 26/30 | 180 |
| Champawat | 0.9371 | 0.1374 | 0.2416 | 0.0787 | 0.6876 | 25/30 | 197 |
| Bijapur | 0.9608 | 0.1531 | 0.2655 | 0.1317 | 0.7286 | 15/22 | 256 |

#### AttentionConvLSTM_L5 L5

| Region | Val Thresh | IoU | F1 | PR-AUC | ROC-AUC | Best Ep | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nainital | 0.9503 | 0.0943 | 0.1724 | 0.0490 | 0.6140 | 20/27 | 233 |
| Almora | 0.9374 | 0.0872 | 0.1604 | 0.0470 | 0.6356 | 9/16 | 126 |
| Champawat | 0.9504 | 0.1141 | 0.2048 | 0.0644 | 0.6181 | 17/24 | 211 |
| Bijapur | 0.9180 | 0.1374 | 0.2417 | 0.1169 | 0.5840 | 5/12 | 190 |

---

## 5. Zero-Shot vs Fine-Tuned Comparison

Δ = Fine-Tuned (PRIMARY) − Zero-Shot

| Model | Region | ZS IoU | FT IoU | Δ IoU | ZS PR-AUC | FT PR-AUC | Δ PR-AUC | Rel. Δ IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ConvLSTM_L3 | Nainital | 0.0247 | 0.0246 | -0.0000 | 0.0100 | 0.0100 | -0.0000 | -0.1% |
| ConvLSTM_L3 | Almora | 0.0271 | 0.0229 | -0.0042 | 0.0137 | 0.0137 | 0.0000 | -15.5% |
| ConvLSTM_L3 | Champawat | 0.0376 | 0.0356 | -0.0020 | 0.0173 | 0.0172 | -0.0001 | -5.3% |
| ConvLSTM_L3 | Bijapur | 0.0849 | 0.0844 | -0.0005 | 0.0557 | 0.0558 | 0.0001 | -0.6% |
| ConvLSTM_L5 | Nainital | 0.0703 | 0.0953 | 0.0250 | 0.0234 | 0.0353 | 0.0119 | 35.6% |
| ConvLSTM_L5 | Almora | 0.0648 | 0.0888 | 0.0240 | 0.0237 | 0.0378 | 0.0142 | 37.1% |
| ConvLSTM_L5 | Champawat | 0.0844 | 0.1126 | 0.0283 | 0.0379 | 0.0542 | 0.0163 | 33.5% |
| ConvLSTM_L5 | Bijapur | 0.1187 | 0.1281 | 0.0094 | 0.0889 | 0.1103 | 0.0214 | 7.9% |
| AttentionConvLSTM_L3 | Nainital | 0.1108 | 0.1111 | 0.0003 | 0.0538 | 0.0555 | 0.0018 | 0.2% |
| AttentionConvLSTM_L3 | Almora | 0.1077 | 0.1097 | 0.0020 | 0.0553 | 0.0562 | 0.0009 | 1.9% |
| AttentionConvLSTM_L3 | Champawat | 0.1274 | 0.1374 | 0.0100 | 0.0724 | 0.0787 | 0.0063 | 7.8% |
| AttentionConvLSTM_L3 | Bijapur | 0.1484 | 0.1531 | 0.0047 | 0.1266 | 0.1317 | 0.0051 | 3.2% |
| AttentionConvLSTM_L5 | Nainital | 0.0751 | 0.0943 | 0.0192 | 0.0331 | 0.0490 | 0.0159 | 25.5% |
| AttentionConvLSTM_L5 | Almora | 0.0735 | 0.0872 | 0.0137 | 0.0360 | 0.0470 | 0.0110 | 18.6% |
| AttentionConvLSTM_L5 | Champawat | 0.0903 | 0.1141 | 0.0238 | 0.0514 | 0.0644 | 0.0130 | 26.4% |
| AttentionConvLSTM_L5 | Bijapur | 0.1344 | 0.1374 | 0.0031 | 0.1022 | 0.1169 | 0.0147 | 2.3% |

---

## 6. Uttarakhand Aggregate (Macro-Average)

| Model | ZS IoU | FT IoU | Δ IoU | ZS PR-AUC | FT PR-AUC | Δ PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| ConvLSTM_L3 | 0.0298 | 0.0277 | -0.0021 | 0.0137 | 0.0136 | -0.0000 |
| ConvLSTM_L5 | 0.0731 | 0.0989 | 0.0258 | 0.0283 | 0.0425 | 0.0141 |
| AttentionConvLSTM_L3 | 0.1153 | 0.1194 | 0.0041 | 0.0605 | 0.0635 | 0.0030 |
| AttentionConvLSTM_L5 | 0.0796 | 0.0985 | 0.0189 | 0.0402 | 0.0535 | 0.0133 |

---

## 7. All-India Aggregate (Macro-Average)

| Model | ZS IoU | FT IoU | Δ IoU | Rel. Δ | ZS PR-AUC | FT PR-AUC | Δ PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ConvLSTM_L3 | 0.0436 | 0.0419 | -0.0017 | -3.9% | 0.0242 | 0.0242 | 0.0000 |
| ConvLSTM_L5 | 0.0845 | 0.1062 | 0.0217 | 25.6% | 0.0435 | 0.0594 | 0.0159 |
| AttentionConvLSTM_L3 | 0.1236 | 0.1278 | 0.0042 | 3.4% | 0.0770 | 0.0805 | 0.0035 |
| AttentionConvLSTM_L5 | 0.0933 | 0.1082 | 0.0149 | 16.0% | 0.0557 | 0.0693 | 0.0136 |

---

## 8. Limitations

1. Fine-tuning on a single year (2021) per region — limited temporal diversity.
2. Centroid approximation retained from Phase 3A — spatial extent underestimated.
3. Binary fire mask only — no weather, terrain, or fuel features.
4. Per-region models are not transferable across regions.
5. VAL threshold derived from 2022 data applied to 2023 — climate variability not accounted for.

---

## 9. Reproducibility

- Seed: 42 (applied before each fine-tuning run)
- All four Australia checkpoints unchanged from Stage 3
- India TEST (2023) evaluated exactly once per (model, region) pair
- PRIMARY threshold frozen from best-val-epoch VAL predictions
- SECONDARY diagnostic threshold computed post-hoc from test predictions
- MPS device used for all training and evaluation

---

## 10. Stage 3 → Stage 4 → Stage 5 Summary

| Stage | Description | Best IoU (India) |
|---|---|---|
| Stage 3 | Australia pretraining | N/A (in-domain: 0.2838) |
| Stage 4 | Zero-shot transfer → India | 0.1236 (AttentionConvLSTM L3) |
| Stage 5 | India fine-tuning | see tables above |