"""Recompute Australia VAL threshold from existing checkpoint and val data."""
import numpy as np
import torch
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import find_optimal_threshold, calculate_metrics

CKPT = Path(__file__).parent.parent / 'models/convlstm/checkpoints/AttentionConvLSTM_L3_best.pt'
VAL_NPZ = Path(__file__).parent.parent / 'data/datasets/international/v1/val_L3.npz'
OUT = Path(__file__).parent.parent / 'research_correction/australia_val_threshold_recompute.json'

model = AttentionConvLSTMModel(in_channels=1, hidden_channels=[32, 16], kernel_size=3, dropout=0.1)
state = torch.load(CKPT, map_location='cpu', weights_only=True)
model.load_state_dict(state)
model.eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded. Params: {n_params}")

with np.load(VAL_NPZ, allow_pickle=False) as d:
    X_val = d['X'].astype(np.float32)
    y_val = d['y'].astype(np.float32)

print(f"Val data: X={X_val.shape}, y={y_val.shape}")
n_fire = int(y_val.sum())
print(f"Val fire cells: {n_fire}, total: {y_val.size}, pos_ratio: {n_fire/y_val.size:.6f}")

all_probs = []
with torch.no_grad():
    for i in range(0, len(X_val), 8):
        xb = torch.from_numpy(X_val[i:i+8]).unsqueeze(2)  # (B,L,1,H,W)
        logits = model(xb)
        all_probs.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())

probs = np.concatenate(all_probs, axis=0)
y_flat = y_val.flatten()
p_flat = probs.flatten()

print(f"Prob range: [{float(p_flat.min()):.6f}, {float(p_flat.max()):.6f}], mean={float(p_flat.mean()):.6f}")

aus_val_thresh = find_optimal_threshold(y_flat, p_flat)
print(f"Australia VAL optimal threshold (exact): {aus_val_thresh:.8f}")
print(f"Training history stored val_threshold at epoch 7:  0.979 (4 sig figs)")

metrics_val = calculate_metrics(y_flat, p_flat, threshold=aus_val_thresh)
iou = metrics_val.get('iou')
f1 = metrics_val.get('f1')
pr_auc = metrics_val.get('pr_auc')
roc_auc = metrics_val.get('roc_auc')
print(f"Val at exact threshold: IoU={iou:.5f} F1={f1:.5f} PR-AUC={pr_auc:.6f} ROC-AUC={roc_auc:.6f}")

# Also compute at stored val threshold
metrics_stored = calculate_metrics(y_flat, p_flat, threshold=0.979)
iou_s = metrics_stored.get('iou')
f1_s = metrics_stored.get('f1')
print(f"Val at stored 0.979: IoU={iou_s:.5f} F1={f1_s:.5f}")

result = {
    'description': 'Australia VAL threshold recomputed from checkpoint and val NPZ at international/v1/',
    'checkpoint': str(CKPT),
    'val_npz': str(VAL_NPZ),
    'n_val_sequences': int(len(X_val)),
    'n_val_fire_cells': int(n_fire),
    'val_total_cells': int(y_val.size),
    'pos_ratio_val': float(n_fire / y_val.size),
    'australia_val_threshold_exact': float(aus_val_thresh),
    'training_history_threshold_ep7': 0.979,
    'threshold_match_4sig': round(aus_val_thresh, 3) == 0.979,
    'val_metrics_at_exact_threshold': {
        'iou': float(iou) if isinstance(iou, (float, np.floating)) else iou,
        'f1': float(f1) if isinstance(f1, (float, np.floating)) else f1,
        'pr_auc': float(pr_auc) if isinstance(pr_auc, (float, np.floating)) else pr_auc,
        'roc_auc': float(roc_auc) if isinstance(roc_auc, (float, np.floating)) else roc_auc,
        'n_positives': int(metrics_val.get('n_positives', 0)),
    },
    'val_metrics_at_stored_0979': {
        'iou': float(iou_s) if isinstance(iou_s, (float, np.floating)) else iou_s,
        'f1': float(f1_s) if isinstance(f1_s, (float, np.floating)) else f1_s,
    },
    'note': (
        'The training history stores val_threshold at epoch 7 as 0.979 (4 significant figures). '
        'This script recomputes the threshold directly from the same model checkpoint applied to the same val NPZ. '
        'The exact computed value confirms or refines the 4-sig-fig stored value.'
    )
}

with open(OUT, 'w') as f:
    json.dump(result, f, indent=2)
print(f"Saved: {OUT}")
