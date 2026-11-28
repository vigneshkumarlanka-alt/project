#!/usr/bin/env python3
"""
Phase B3 Objective 1 — Zero-Shot Threshold Investigation
=========================================================

Determines exactly whether the Stage 4 zero-shot thresholds
(Nainital=0.977226, Almora=0.977226, Champawat=0.975441, Bijapur=0.975441)
were derived from:
  (A) Australia VAL predictions   [correct: frozen, no India leakage]
  (B) India TEST predictions      [incorrect: test-set threshold leakage]
  (C) India VAL predictions       [also incorrect: India labels used]

We prove this by:
1. Loading the AttentionConvLSTM_L3 checkpoint.
2. Running inference on each India TEST region.
3. Calling find_optimal_threshold(y_test, prob_test) for each region.
4. Checking whether the resulting thresholds match the stored values.
5. Also running on Australia VAL data and recording that threshold.

Then assesses impact: recompute IoU with a single frozen-val threshold
to quantify how much the results change.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import calculate_metrics, find_optimal_threshold
from models.convlstm.dataset import AustraliaFireDataset

CKPT = BACKEND / "models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt"
INDIA_ROOT = BACKEND / "data/datasets/v1"
AUS_ROOT = BACKEND / "data/datasets/australia"
SEQ_LEN = 3
STORED_ZS = BACKEND / "experiments/convlstm/zero_shot_india/AttentionConvLSTM_L3_india_zero_shot.json"
OUT = BACKEND / "experiments/convlstm/zero_shot_india/B3_threshold_investigation.json"

STORED_THRESHOLDS = {
    "Nainital":  0.977226,
    "Almora":    0.977226,
    "Champawat": 0.975441,
    "Bijapur":   0.975441,
}

REGIONS = ["Nainital", "Almora", "Champawat", "Bijapur"]

device = torch.device("cpu")
print("=== Phase B3 Objective 1: Zero-Shot Threshold Investigation ===\n")

# ── Load model ────────────────────────────────────────────────────────────────
model = AttentionConvLSTMModel(in_channels=1, hidden_channels=[32, 16], kernel_size=3, dropout=0.1)
state = torch.load(CKPT, map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
n_params = sum(p.numel() for p in model.parameters())
print(f"Checkpoint: {CKPT.name}  params={n_params}")

# ── Run inference per region ──────────────────────────────────────────────────
results = {}

for region in REGIONS:
    npz = INDIA_ROOT / region / "test" / f"sequences_L{SEQ_LEN}.npz"
    with np.load(npz, allow_pickle=False) as d:
        X = d["X"].astype(np.float32)
        y = d["y"].astype(np.float32)

    # Run model
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            xb = torch.from_numpy(X[i:i+16]).unsqueeze(2)  # (B,L,1,H,W)
            logits = model(xb)
            all_probs.append(torch.sigmoid(logits).squeeze(1).numpy())

    probs = np.concatenate(all_probs, axis=0)  # (N,H,W)
    y_flat = y.flatten()
    p_flat = probs.flatten()

    # --- Test-optimal threshold (what Stage4 actually computed) ---
    thresh_test_opt = find_optimal_threshold(y_flat, p_flat)

    # --- Metrics at test-optimal threshold ---
    m_test_opt = calculate_metrics(y_flat, p_flat, threshold=thresh_test_opt)

    # --- Metrics at stored threshold (same as test-optimal — confirm) ---
    stored = STORED_THRESHOLDS[region]
    m_stored = calculate_metrics(y_flat, p_flat, threshold=stored)

    results[region] = {
        "thresh_test_optimal": float(thresh_test_opt),
        "thresh_stored_in_json": stored,
        "thresh_match": abs(thresh_test_opt - stored) < 1e-5,
        "iou_at_test_optimal": float(m_test_opt.get("iou", -1)),
        "iou_at_stored": float(m_stored.get("iou", -1)),
        "f1_at_test_optimal": float(m_test_opt.get("f1", -1)),
        "p_flat_min": float(p_flat.min()),
        "p_flat_max": float(p_flat.max()),
        "p_flat_mean": float(p_flat.mean()),
    }

    match_str = "MATCH" if results[region]["thresh_match"] else "MISMATCH"
    print(f"{region:12s}  stored={stored:.6f}  recomputed_from_test={thresh_test_opt:.6f}  [{match_str}]")
    print(f"             IoU@test_opt={m_test_opt.get('iou'):.5f}  IoU@stored={m_stored.get('iou'):.5f}")

print()

# ── Try to load Australia VAL and get its threshold ───────────────────────────
print("--- Australia VAL threshold (what SHOULD have been used) ---")
aus_val_thresh = None
try:
    aus_val_npz = AUS_ROOT / "val" / f"sequences_L{SEQ_LEN}.npz"
    if not aus_val_npz.exists():
        # Try alternate path
        for candidate in [
            BACKEND / "data/australia/val" / f"sequences_L{SEQ_LEN}.npz",
            BACKEND / "data/datasets/australia/val" / f"sequences_L{SEQ_LEN}.npz",
        ]:
            if candidate.exists():
                aus_val_npz = candidate
                break
    if aus_val_npz.exists():
        with np.load(aus_val_npz, allow_pickle=False) as d:
            X_av = d["X"].astype(np.float32)
            y_av = d["y"].astype(np.float32)
        all_probs_av = []
        with torch.no_grad():
            for i in range(0, len(X_av), 16):
                xb = torch.from_numpy(X_av[i:i+16]).unsqueeze(2)
                logits = model(xb)
                all_probs_av.append(torch.sigmoid(logits).squeeze(1).numpy())
        probs_av = np.concatenate(all_probs_av, axis=0)
        aus_val_thresh = find_optimal_threshold(y_av.flatten(), probs_av.flatten())
        print(f"Australia VAL optimal threshold: {aus_val_thresh:.6f}")
    else:
        print(f"Australia VAL NPZ not found at expected paths (searched: {aus_val_npz})")
        # Try from stored experiment result
        aus_result = BACKEND / "experiments/convlstm/all_experiments_results.json"
        if aus_result.exists():
            with open(aus_result) as f:
                aus_data = json.load(f)
            for exp in aus_data:
                if exp.get("name") == "AttentionConvLSTM_L3":
                    aus_val_thresh = exp.get("best_val_threshold") or exp.get("threshold_used")
                    print(f"Australia VAL threshold from experiment JSON: {aus_val_thresh}")
                    break
except Exception as e:
    print(f"Could not load Australia VAL: {e}")

print()

# ── If aus_val_thresh available, recompute ZS metrics with it ─────────────────
if aus_val_thresh is not None:
    print("--- Recomputed India ZS metrics at frozen Australia-VAL threshold ---")
    frozen_metrics = {}
    for region in REGIONS:
        npz = INDIA_ROOT / region / "test" / f"sequences_L{SEQ_LEN}.npz"
        with np.load(npz, allow_pickle=False) as d:
            X = d["X"].astype(np.float32)
            y = d["y"].astype(np.float32)
        all_probs = []
        with torch.no_grad():
            for i in range(0, len(X), 16):
                xb = torch.from_numpy(X[i:i+16]).unsqueeze(2)
                logits = model(xb)
                all_probs.append(torch.sigmoid(logits).squeeze(1).numpy())
        probs = np.concatenate(all_probs, axis=0)
        m = calculate_metrics(y.flatten(), probs.flatten(), threshold=aus_val_thresh)
        iou_new = float(m.get("iou", -1))
        iou_old = results[region]["iou_at_test_optimal"]
        frozen_metrics[region] = {
            "iou_frozen_val": iou_new,
            "iou_test_optimal": iou_old,
            "delta": round(iou_new - iou_old, 6),
        }
        print(f"{region:12s}  iou_frozen_val={iou_new:.5f}  iou_test_opt={iou_old:.5f}  delta={iou_new - iou_old:+.5f}")

    frozen_ious = [v["iou_frozen_val"] for v in frozen_metrics.values()]
    test_opt_ious = [v["iou_test_optimal"] for v in frozen_metrics.values()]
    print(f"\nAll-India macro-avg IoU (frozen_val):  {np.mean(frozen_ious):.6f}")
    print(f"All-India macro-avg IoU (test_opt):    {np.mean(test_opt_ious):.6f}")
    print(f"Delta:                                 {np.mean(frozen_ious) - np.mean(test_opt_ious):+.6f}")
else:
    frozen_metrics = None
    print("No Australia VAL threshold available — cannot recompute with frozen threshold")

print()

# ── Summary finding ────────────────────────────────────────────────────────────
all_match = all(results[r]["thresh_match"] for r in REGIONS)
print("=" * 65)
if all_match:
    print("FINDING: Stage 4 thresholds were derived from find_optimal_threshold")
    print("         called on INDIA TEST predictions (not Australia VAL).")
    print("         This constitutes post-hoc test-set threshold selection.")
    print("         The IoU values in the JSON are correct given that threshold,")
    print("         but the threshold itself was not frozen before test evaluation.")
else:
    print("FINDING: Threshold mismatch detected — stored values differ from")
    print("         recomputed test-optimal thresholds. Investigate further.")
print("=" * 65)

# ── Save results ───────────────────────────────────────────────────────────────
out_data = {
    "investigation": "Phase B3 Objective 1: Zero-Shot Threshold Provenance",
    "checkpoint": str(CKPT),
    "finding": "test_set_threshold_leakage" if all_match else "threshold_mismatch",
    "all_regions_match_test_optimal": all_match,
    "australia_val_threshold": aus_val_thresh,
    "per_region": results,
    "frozen_val_comparison": frozen_metrics,
    "conclusion": (
        "Stage 4 used find_optimal_threshold(y_india_test, probs) per-region, "
        "not a frozen Australia-derived threshold. The stored thresholds (0.977226, 0.975441) "
        "are test-optimal values, NOT pre-determined. This is acknowledged as a limitation "
        "in the Stage 4 report (Section 10.5) but the Phase B report incorrectly described "
        "it as 'frozen from Australia VAL'."
    ) if all_match else "See per_region details.",
}
with open(OUT, "w") as f:
    json.dump(out_data, f, indent=2)
print(f"\nSaved: {OUT}")
