# FireSight AI — Model Configuration

## Production Model: AttentionConvLSTM_L3

**Source**: Extracted from actual experiment result JSON files and source code.  
**Result type**: OBSERVED

## Architecture

| Parameter | Value |
|---|---|
| Class | AttentionConvLSTMModel |
| Total parameters | 70,546 |
| Sequence length (T) | 3 |
| Input channels (C) | 1 (binary fire mask) |
| Hidden channels | [32, 16] |
| Kernel size | 3×3 |
| Dropout | 0.1 |
| Input shape | [B, T=3, C=1, H, W] |
| Output | [B, 1, H, W] logits |

## Pretraining (Stage 3 — Australia)

| Parameter | Value |
|---|---|
| Dataset | Australia NSW Black Summer |
| Source | NASA FIRMS VIIRS_SNPP_SP |
| Period | 2019-09-01 to 2020-03-31 |
| Train sequences | 1,428 |
| Val sequences | 336 |
| Test sequences | 684 |
| Batch size | 8 |
| Learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Optimizer | Adam |
| Scheduler | CosineAnnealingLR |
| Max epochs | 50 |
| Patience | 7 |
| Loss | BCEWithLogitsLoss |
| pos_weight cap | 200.0 |
| Seed | 42 |
| Best epoch | 7 / 14 |
| Training time | 1753.4 s |
| Device | CPU |

## Fine-Tuning (Stage 5 — India)

| Parameter | Value |
|---|---|
| Train data | India TRAIN 2021 (per region) |
| Val data | India VAL 2022 |
| Test data | India TEST 2023 |
| Learning rate | 5e-5 (10× lower than pretraining) |
| Max epochs | 30 |
| Gradient clip | max_norm=1.0 |
| Scope | Full model (all layers) |
| Threshold | Frozen from VAL at best epoch |
| Device | MPS (Apple Silicon) |

## Region Configurations

| Region | State | Bbox | Grid |
|---|---|---|---|
| Nainital | Uttarakhand | W=79.0, S=29.0, E=80.0, N=30.0 | 60×110 |
| Almora | Uttarakhand | W=79.3, S=29.4, E=80.3, N=30.4 | 61×100 |
| Champawat | Uttarakhand | W=79.9, S=29.2, E=80.6, N=30.1 | 90×71 |
| Bijapur | Chhattisgarh | W=80.7, S=18.5, E=81.5, N=19.8 | 131×80 |

Grid resolution: ~0.01°/pixel (~1.1 km at Indian latitudes)
