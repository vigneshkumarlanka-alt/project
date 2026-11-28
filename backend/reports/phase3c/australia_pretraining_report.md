# Phase 3C Stage 3 - Australia ConvLSTM Pretraining Report

**Generated**: 2026-09-04 10:01:27
**Region**: Australia_NSW_BlackSummer
**Source**: NASA FIRMS VIIRS_SNPP_SP
**Period**: 2019-09-01 to 2020-03-31

---

## Architecture

| Property | Value |
|---|---|
| Hidden channels | [32, 16] |
| Kernel size | 3 x 3 |
| Dropout | 0.1 |
| Input channels | 1 (binary fire mask) |
| Output | [B, 1, 128, 128] logits |

---

## Training Configuration

| Parameter | Value |
|---|---|
| Batch size | 8 |
| Learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Optimizer | Adam |
| Scheduler | CosineAnnealingLR |
| Early stopping patience | 7 |
| Early stopping metric | val PR-AUC |
| pos_weight cap | 200.0 |
| Seed | 42 |

---

## Results Summary

### Validation Results (Best Epoch)

| Experiment | Device | Params | Best Epoch | Val PR-AUC | Val F1 | Val IoU |
|---|---|---:|---:|---:|---:|---:|
| ConvLSTM_L3 | cpu | 65,873 | 2 | 0.2514 | 0.4488 | 0.2893 |
| ConvLSTM_L5 | cpu | 65,873 | 34 | 0.3837 | 0.4740 | 0.3106 |
| AttentionConvLSTM_L3 | cpu | 70,546 | 7 | 0.4269 | 0.5606 | 0.3895 |
| AttentionConvLSTM_L5 | mps | 70,546 | 1 | 0.4266 | 0.5409 | 0.3707 |

### Test Results

| Experiment | Device | IoU | F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| ConvLSTM_L3 | cpu | 0.1355 | 0.2386 | 0.5763 | 0.1504 | 0.0883 | 0.7290 |
| ConvLSTM_L5 | cpu | 0.2169 | 0.3565 | 0.3484 | 0.3649 | 0.1794 | 0.7799 |
| AttentionConvLSTM_L3 | cpu | 0.2838 | 0.4421 | 0.4217 | 0.4646 | 0.2460 | 0.7511 |
| AttentionConvLSTM_L5 | mps | 0.2131 | 0.3513 | 0.4366 | 0.2938 | 0.2200 | 0.7648 |

---

## Training Details

### ConvLSTM_L3 (Device: cpu)

- Model class: ConvLSTMModel
- Parameters: 65,873
- Best epoch: 2 / 9
- Training time: 4243.9s
- Checkpoint: models/convlstm/checkpoints/ConvLSTM_L3_best.pt

### ConvLSTM_L5 (Device: cpu)

- Model class: ConvLSTMModel
- Parameters: 65,873
- Best epoch: 34 / 41
- Training time: 7289.7s
- Checkpoint: models/convlstm/checkpoints/ConvLSTM_L5_best.pt

### AttentionConvLSTM_L3 (Device: cpu)

- Model class: AttentionConvLSTMModel
- Parameters: 70,546
- Best epoch: 7 / 14
- Training time: 1753.4s
- Checkpoint: models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt

### AttentionConvLSTM_L5 (Device: mps)

- Model class: AttentionConvLSTMModel
- Parameters: 70,546
- Best epoch: 1 / 8
- Training time: 526.3s
- Checkpoint: models/convlstm/checkpoints/AttentionConvLSTM_L5_mps_best.pt

---

## Checkpoints

- models/convlstm/checkpoints/ConvLSTM_L3_best.pt (device: cpu)
- models/convlstm/checkpoints/ConvLSTM_L5_best.pt (device: cpu)
- models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt (device: cpu)
- models/convlstm/checkpoints/AttentionConvLSTM_L5_mps_best.pt (device: mps)

---

## Device Notes

- ConvLSTM L3, ConvLSTM L5, AttentionConvLSTM L3: trained on CPU
- AttentionConvLSTM L5: trained on MPS (Apple Silicon GPU)
- All experiments use identical hyperparameters and random seed for comparability

---

## Limitations

1. Centroid approximation: One lit cell per fire event per day.
2. Val split thin: January 2020 only.
3. CPU training for first 3 experiments; MPS for AttentionConvLSTM L5.
4. Capped pos_weight at 200 (raw ratio ~19k).
5. Single feature: binary fire mask only.

---

## Reproducibility

- Seed: 42
- All random states seeded before each experiment
- Deterministic patch layout (Phase 3C Stage 2)
- No data augmentation
- Checkpoint reloaded for test evaluation