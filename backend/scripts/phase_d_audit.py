#!/usr/bin/env python3
"""Phase D audit: inspect training histories and checkpoint integrity."""
import json, numpy as np, torch, hashlib, os
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
CR = BACKEND / "experiments" / "convlstm" / "cross_region"
DATA = BACKEND / "data" / "datasets" / "v1"
CKPT_PRETRAINED = BACKEND / "models" / "convlstm" / "checkpoints" / "AttentionConvLSTM_L3_best.pt"

import sys; sys.path.insert(0, str(BACKEND))
from models.convlstm.attention_convlstm import AttentionConvLSTMModel

def ckpt_hash(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def load_model_verify(ckpt_path):
    """Load model and verify state_dict loads cleanly."""
    model = AttentionConvLSTMModel(in_channels=1, hidden_channels=[32,16], kernel_size=3, dropout=0.1)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    return model, n

print("=" * 70)
print("PHASE D INITIAL AUDIT")
print("=" * 70)

# --- Checkpoints ---
print("\n--- Checkpoint Inventory ---")
for name in ['D1_UK_to_Bijapur_best.pt', 'D2_Bijapur_to_UK_best.pt']:
    p = CR / name
    if p.exists():
        h = ckpt_hash(p)
        model, n = load_model_verify(p)
        print(f"  {name}")
        print(f"    size: {os.path.getsize(p)} bytes")
        print(f"    md5:  {h}")
        print(f"    params: {n}")
        print(f"    load: OK")
    else:
        print(f"  MISSING: {name}")

# Also hash pretrained checkpoint
print(f"\n  Pretrained (Australia): {CKPT_PRETRAINED.name}")
print(f"    md5: {ckpt_hash(CKPT_PRETRAINED)}")
model_pre, n_pre = load_model_verify(CKPT_PRETRAINED)
print(f"    params: {n_pre}")

# --- Training histories ---
print("\n--- D1 Training History ---")
d1 = json.loads((CR / 'D1_UK_to_Bijapur_train_result.json').read_text())
print(f"  best_epoch: {d1['best_epoch']}, total: {d1['total_epochs']}, time: {d1['training_time_sec']/3600:.2f}h")
print(f"  best_val_pr_auc: {d1['best_val_pr_auc']}, best_val_threshold: {d1['best_val_threshold']}")
print(f"  stop reason: patience=7, last improvement at ep {d1['best_epoch']}, ran to ep {d1['total_epochs']}")
hist1 = d1['history']
print(f"  Ep | train_loss | val_pr_auc | val_iou    | val_threshold | lr")
for h in hist1:
    print(f"  {h['epoch']:2d} | {h['train_loss']:.6f}   | {h['val_pr_auc']:.6f}   | {h['val_iou']:.6f}   | {h['val_threshold']:.6f}      | {h['lr']:.4e}")

print("\n--- D2 Training History ---")
d2 = json.loads((CR / 'D2_Bijapur_to_UK_train_result.json').read_text())
print(f"  best_epoch: {d2['best_epoch']}, total: {d2['total_epochs']}, time: {d2['training_time_sec']/3600:.2f}h")
print(f"  best_val_pr_auc: {d2['best_val_pr_auc']}, best_val_threshold: {d2['best_val_threshold']}")
hist2 = d2['history']
print(f"  Ep | train_loss | val_pr_auc | val_iou    | val_threshold | lr")
for h in hist2:
    print(f"  {h['epoch']:2d} | {h['train_loss']:.6f}   | {h['val_pr_auc']:.6f}   | {h['val_iou']:.6f}   | {h['val_threshold']:.6f}      | {h['lr']:.4e}")

# Convergence analysis for D2
pr_aucs = [h['val_pr_auc'] for h in hist2]
last5 = pr_aucs[-5:]
print(f"\n  D2 last-5 val_pr_auc: {[round(x,6) for x in last5]}")
still_improving = pr_aucs[-1] > pr_aucs[-2]
print(f"  Still improving at ep30? {still_improving}")
print(f"  At ep30, lr={hist2[-1]['lr']:.4e} (near zero -- CosineAnnealingLR end)")

# --- Dataset inventory ---
print("\n--- Dataset Inventory ---")
regions_splits = [
    ('Nainital', ['train', 'val', 'test']),
    ('Almora', ['train', 'val', 'test']),
    ('Champawat', ['train', 'val', 'test']),
    ('Bijapur', ['train', 'val', 'test']),
]
for region, splits in regions_splits:
    for split in splits:
        for L in [3, 5]:
            p = DATA / region / split / f"sequences_L{L}.npz"
            if p.exists():
                with np.load(p, allow_pickle=False) as d:
                    X, y = d['X'], d['y']
                pos = int(y.sum())
                print(f"  {region:12s}/{split:5s}/L{L}: X={X.shape} y={y.shape} n_pos={pos} pos_ratio={pos/y.size:.6f}")

# --- Verify test result vs checkpoint ---
print("\n--- Test Result / Checkpoint Cross-Check ---")
d1_test = json.loads((CR / 'D1_UK_to_Bijapur_test_result.json').read_text())
d2_test = json.loads((CR / 'D2_Bijapur_to_UK_test_result.json').read_text())

for name, test_r in [('D1', d1_test), ('D2', d2_test)]:
    ckpt_in_json = test_r['checkpoint']
    expected_ckpt = str(CR / f"{'D1_UK_to_Bijapur_best.pt' if name=='D1' else 'D2_Bijapur_to_UK_best.pt'}")
    match = Path(ckpt_in_json).name == Path(expected_ckpt).name
    thresh_match = abs(test_r['primary_threshold'] - (d1 if name=='D1' else d2)['best_val_threshold']) < 1e-8
    print(f"  {name}: checkpoint_filename_match={match}, threshold_match={thresh_match}")
    print(f"      checkpoint in JSON: {Path(ckpt_in_json).name}")
    print(f"      threshold in test: {test_r['primary_threshold']} | train: {(d1 if name=='D1' else d2)['best_val_threshold']}")

print("\n--- Protocol Compliance Check ---")
# D1: threshold should come from UK VAL, not Bijapur test
# D2: threshold should come from Bijapur VAL, not UK test
print("  D1: val split = 'India VAL 2022 (SOURCE region only)' -> Nainital+Almora+Champawat VAL 2022")
print(f"      config confirms: {d1.get('config_path', 'N/A')}")
print("  D2: val split = 'India VAL 2022 (SOURCE region only)' -> Bijapur VAL 2022")

# Check that val metrics region counts match
d1_val = d1['best_val_metrics']
d2_val = d2['best_val_metrics']
print(f"  D1 val n_total: {d1_val['n_total']} (UK 3-region val pool)")
print(f"  D2 val n_total: {d2_val['n_total']} (Bijapur val)")

# Check UK 3-region val size
uk_val_total = 0
uk_val_pos = 0
for region in ['Nainital', 'Almora', 'Champawat']:
    p = DATA / region / 'val' / 'sequences_L3.npz'
    with np.load(p, allow_pickle=False) as d:
        uk_val_total += d['y'].size
        uk_val_pos += int(d['y'].sum())
print(f"  Computed UK val n_total: {uk_val_total}, n_pos: {uk_val_pos}")
print(f"  D1 val n_total matches UK pool: {d1_val['n_total'] == uk_val_total}")

bij_val_total = 0
bij_val_pos = 0
p = DATA / 'Bijapur' / 'val' / 'sequences_L3.npz'
with np.load(p, allow_pickle=False) as d:
    bij_val_total = d['y'].size
    bij_val_pos = int(d['y'].sum())
print(f"  Computed Bijapur val n_total: {bij_val_total}, n_pos: {bij_val_pos}")
print(f"  D2 val n_total matches Bijapur: {d2_val['n_total'] == bij_val_total}")

print("\n--- Audit COMPLETE ---")
