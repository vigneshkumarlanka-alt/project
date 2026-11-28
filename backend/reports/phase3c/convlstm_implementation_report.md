# Phase 3C Stage 3 — ConvLSTM Implementation Report

**Status**: IMPLEMENTATION COMPLETE — Training in progress  
**Date**: 2026-09-03  
**Stage**: Phase 3C Stage 3 — Australia Pretraining

---

## 1. Architecture Overview

### 1.1 ConvLSTM

A Convolutional LSTM replaces the standard LSTM's matrix-vector products with
2-D same-padded convolutions, jointly capturing spatial and temporal fire-spread
dependencies in a single recurrent pass.

**Key equations (per time step t):**

```
i_t = σ(W_xi * X_t + W_hi * H_{t-1} + b_i)    (input gate)
f_t = σ(W_xf * X_t + W_hf * H_{t-1} + b_f)    (forget gate)
g_t = tanh(W_xg * X_t + W_hg * H_{t-1} + b_g)  (cell gate)
o_t = σ(W_xo * X_t + W_ho * H_{t-1} + b_o)    (output gate)
C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t
H_t = o_t ⊙ tanh(C_t)
```

where `*` is a spatial Conv2d with same-padding (output H,W = input H,W).

**Architecture configuration:**

| Layer | Type | In channels | Out channels | Kernel |
|---|---|---:|---:|---:|
| ConvLSTM cell 1 | ConvLSTMCell | 1 | 32 | 3×3 |
| ConvLSTM cell 2 | ConvLSTMCell | 32 | 16 | 3×3 |
| Prediction head | Conv2d | 16 | 1 | 1×1 |

**Tensor flow:**

```
Input:        [B, T, 1, H, W]
              ↓  (T sequential ConvLSTM steps)
Last H_T:     [B, 16, H, W]
              ↓  optional Dropout2d(0.1)
Head:         [B, 1, H, W]     ← logits (raw, pre-sigmoid)
```

**Parameter count**: 65,873

### 1.2 Attention-ConvLSTM

Same stacked ConvLSTM backbone, augmented with a **temporal-spatial attention**
module on the last layer's hidden-state sequence.

**Attention mechanism:**

| Property | Value |
|---|---|
| Dimension operated on | Temporal (T hidden states from last ConvLSTM layer) |
| Score network | 1×1 Conv2d: C_h → 1 scalar per pixel |
| Weight generation | softmax over T axis per pixel |
| Context | Σ_t α_t · H_t  →  [B, C_h, H, W] |
| Fusion | concat(context, H_T) → 3×3 Conv2d+BN+ReLU → C_h |

**Why this is real attention:** Each pixel independently learns which time step
was most informative for the prediction. The model can, for example, weight
3-days-ago heavily if fire spread was more active then, rather than always
trusting the most recent hidden state.

**Tensor flow (additions over base ConvLSTM):**

```
Hidden seq:   [B, T, 16, H, W]     ← collected from last layer
Score conv:   [B, T, 1, H, W]      ← 1×1 conv, shared across T
Softmax(T):   [B, T, 1, H, W]      ← attention weights α
Context:      [B, 16, H, W]        ← weighted sum over T
Concat:       [B, 32, H, W]        ← context + H_T
Fusion conv:  [B, 16, H, W]        ← 3×3 conv+BN+ReLU
Head:         [B, 1, H, W]         ← logits
```

**Parameter count**: 70,546 (+4,673 over base ConvLSTM)

---

## 2. Dataset Loader

**File**: `models/convlstm/dataset.py`

- Loads `{split}_L{T}.npz` files from `data/datasets/international/v1/`
- Adds channel dimension explicitly: X `[N, T, H, W]` → `[N, T, 1, H, W]`
- Target: y `[N, H, W]` → `[N, 1, H, W]`
- Returns float32 tensors
- Channel is index 1 for X, index 0 for y — documented and tested

---

## 3. Class Imbalance Handling

The raw positive/negative ratio for Australia train_L3 is **1:19,334**.
An uncapped `pos_weight` causes gradient explosions and model collapse.

**Strategy**: Compute raw `n_neg / n_pos` ratio from actual training data,
then **cap at 200**. This gives fire cells 200× the gradient signal of
background cells while remaining numerically stable.

| Split | Fire cells | Total cells | Pos ratio | Raw weight | Applied weight |
|---|---:|---:|---:|---:|---:|
| train_L3 | 1,210 | 23,396,352 | 0.000052 | 19,335 | **200** |
| train_L5 | 1,182 | 23,003,136 | 0.000051 | 19,461 | **200** |

Cap value is recorded in the experiment configuration JSON.

**Loss function**: `BCEWithLogitsLoss(pos_weight=tensor([200.0]))`  
Using logits (not probabilities) for numerical stability.

---

## 4. Training Infrastructure

**File**: `models/convlstm/trainer.py`

| Component | Choice | Justification |
|---|---|---|
| Optimizer | Adam | Standard for ConvLSTM; momentum + adaptive LR |
| Scheduler | CosineAnnealingLR | Smooth decay; prevents oscillations near convergence |
| Early stopping | val PR-AUC, patience=7 | PR-AUC most informative under severe imbalance |
| Gradient clipping | max_norm=1.0 | Prevents gradient explosion from large pos_weight |
| Batch size | 8 | Memory-safe for 128×128 sequences on CPU |
| LR | 5e-4 | Standard starting point for Adam on spatial tasks |
| Seed | 42 | All numpy, torch, Python random states seeded |

---

## 5. Sanity Test Results (Before Training)

All 25 tests passed:

```
25 passed in 1.08s
```

Tests verified:
- Dataset loader shapes [T, 1, H, W] / [1, H, W]
- Binary dtype float32
- Channel dimension present
- Value range [0, 1]
- pos_weight capping
- ConvLSTMCell forward shape
- State initialisation
- Hidden state propagation
- ConvLSTMModel L3/L5 forward shape [2, 1, 8, 8]
- Output finite (no NaN/Inf)
- Backward pass (non-zero gradients)
- Loss computable
- Parameter count > 0
- Deterministic under same seed
- predict_proba in [0, 1]
- Attention-ConvLSTM L3/L5 shapes
- Attention weights sum to 1 over T
- Attention model has more params than base
- forward_with_attention shapes
- Checkpoint reload reproduces identical output

---

## 6. Files Created

| File | Purpose |
|---|---|
| `models/convlstm/__init__.py` | Package init |
| `models/convlstm/convlstm.py` | ConvLSTMCell + ConvLSTMModel |
| `models/convlstm/attention_convlstm.py` | TemporalSpatialAttention + AttentionConvLSTMModel |
| `models/convlstm/dataset.py` | AustraliaFireDataset + make_dataloaders + compute_pos_weight |
| `models/convlstm/trainer.py` | train() + evaluate_on_test() + set_seed() |
| `scripts/train_australia_convlstm.py` | CLI training script for all 4 experiments |
| `tests/test_convlstm.py` | 25-test sanity suite |

---

## 7. Limitations

1. CPU-only training — no GPU available
2. Centroid approximation: one lit cell per event per day
3. pos_weight capped at 200 (raw ~19k) — may underweight fire cells
4. Single binary fire-mask feature only
5. Val split thin (~214 L3 usable sequences)
