"""
Re-run India zero-shot evaluation with EXACT Australia VAL threshold.
Uses the exact recomputed threshold (0.97898483) rather than the 4-sig-fig stored value (0.979).
This is the definitive leakage-free primary result for Experiment B.
"""
import numpy as np
import torch
import sys
import json
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import calculate_metrics

CKPT = Path(__file__).parent.parent / 'models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt'
INDIA_ROOT = Path(__file__).parent.parent / 'data/datasets/v1'
OUT = Path(__file__).parent / 'zs_india_exact_valfrozen.json'

# Exact Australia VAL threshold from recompute_aus_val_threshold.py
AUS_VAL_THRESH_EXACT = 0.97898483  # recomputed from international/v1/val_L3.npz
AUS_VAL_THRESH_STORED = 0.979      # stored at 4 sig figs in training history

REGIONS = ["Nainital", "Almora", "Champawat", "Bijapur"]
SEQ_LEN = 3

model = AttentionConvLSTMModel(in_channels=1, hidden_channels=[32, 16], kernel_size=3, dropout=0.1)
state = torch.load(CKPT, map_location='cpu', weights_only=True)
model.load_state_dict(state)
model.eval()
print(f"Model loaded. Params: {sum(p.numel() for p in model.parameters())}")
print(f"Using exact Australia VAL threshold: {AUS_VAL_THRESH_EXACT}")

region_results = []
for region in REGIONS:
    npz = INDIA_ROOT / region / "test" / f"sequences_L{SEQ_LEN}.npz"
    with np.load(npz, allow_pickle=False) as d:
        X = d['X'].astype(np.float32)
        y = d['y'].astype(np.float32)

    all_probs = []
    with torch.no_grad():
        for i in range(0, len(X), 8):
            xb = torch.from_numpy(X[i:i+8]).unsqueeze(2)
            logits = model(xb)
            all_probs.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    y_flat = y.flatten()
    p_flat = probs.flatten()

    m_exact = calculate_metrics(y_flat, p_flat, threshold=AUS_VAL_THRESH_EXACT)
    m_stored = calculate_metrics(y_flat, p_flat, threshold=AUS_VAL_THRESH_STORED)

    def safe_float(v):
        return float(v) if isinstance(v, (float, int, np.floating)) else v

    result = {
        "region": region,
        "n_sequences": int(len(X)),
        "n_fire_cells": int(y.sum()),
        "n_total_cells": int(y.size),
        "pos_ratio": float(y.sum() / y.size),
        "threshold_exact": AUS_VAL_THRESH_EXACT,
        "threshold_stored": AUS_VAL_THRESH_STORED,
        "metrics_exact": {k: safe_float(v) for k, v in m_exact.items()},
        "metrics_stored": {k: safe_float(v) for k, v in m_stored.items()},
    }
    region_results.append(result)
    print(f"{region:12s}  IoU_exact={safe_float(m_exact.get('iou')):.5f}  IoU_stored={safe_float(m_stored.get('iou')):.5f}  "
          f"F1_exact={safe_float(m_exact.get('f1')):.5f}")

# Aggregates
uk_regions = [r for r in region_results if r['region'] in ['Nainital','Almora','Champawat']]
all_regions = region_results

for label, group in [('Uttarakhand', uk_regions), ('All_India', all_regions)]:
    for thresh_key, metric_key in [('exact', 'metrics_exact'), ('stored', 'metrics_stored')]:
        ious = [r[metric_key].get('iou', 0) for r in group]
        f1s = [r[metric_key].get('f1', 0) for r in group]
        pr_aucs = [r[metric_key].get('pr_auc', 0) for r in group]
        roc_aucs = [r[metric_key].get('roc_auc', 0) for r in group]
        print(f"{label} ({thresh_key}): macro IoU={np.mean(ious):.6f} F1={np.mean(f1s):.6f}")

out = {
    "description": "India zero-shot evaluation with EXACT Australia VAL threshold (recomputed from checkpoint + val NPZ)",
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "checkpoint": str(CKPT),
    "threshold_exact": AUS_VAL_THRESH_EXACT,
    "threshold_source": "recompute_aus_val_threshold.py — find_optimal_threshold on data/datasets/international/v1/val_L3.npz",
    "threshold_stored_4sig": AUS_VAL_THRESH_STORED,
    "threshold_match": round(AUS_VAL_THRESH_EXACT, 3) == AUS_VAL_THRESH_STORED,
    "region_results": region_results,
    "aggregates": {}
}

for label, group in [('Uttarakhand', uk_regions), ('All_India', all_regions)]:
    for thresh_key, metric_key in [('exact', 'metrics_exact'), ('stored', 'metrics_stored')]:
        ious = [r[metric_key].get('iou', 0) for r in group]
        f1s = [r[metric_key].get('f1', 0) for r in group]
        pr_aucs = [r[metric_key].get('pr_auc', 0) for r in group]
        roc_aucs = [r[metric_key].get('roc_auc', 0) for r in group]
        precs = [r[metric_key].get('precision', 0) for r in group]
        recs = [r[metric_key].get('recall', 0) for r in group]
        out['aggregates'][f"{label}_{thresh_key}"] = {
            "regions": [r['region'] for r in group],
            "threshold": AUS_VAL_THRESH_EXACT if thresh_key == 'exact' else AUS_VAL_THRESH_STORED,
            "macro_iou": float(np.mean(ious)),
            "macro_f1": float(np.mean(f1s)),
            "macro_precision": float(np.mean(precs)),
            "macro_recall": float(np.mean(recs)),
            "macro_pr_auc": float(np.mean(pr_aucs)),
            "macro_roc_auc": float(np.mean(roc_aucs)),
        }

with open(OUT, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved: {OUT}")
